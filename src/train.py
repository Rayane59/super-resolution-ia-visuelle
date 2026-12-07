"""Train one YAML experiment and save best/last checkpoints plus measured history."""
import argparse
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.utils.data import DataLoader
import yaml

from .datasets import SRDataset, div2k_paths
from .losses import AlexFeatures, discriminator_loss, generator_adversarial_loss
from .metrics import fidelity
from .models import build_model
from .models.diffusion import DiffusionSR
from .models.gan import PatchDiscriminator
from .utils import device_for, peak_mib, seed_everything, sync, write_csv


@dataclass
class Config:
    method: str
    scale: int
    patch: int
    lr: float
    epochs: int
    batch: int
    seed: int
    width: int
    blocks: int
    workers: int = 2
    repeats: int = 1
    accum: int = 1
    amp: bool = True
    warmup_epochs: int = 0
    lr_d: float = 0.0001
    perceptual_weight: float = 0.05
    adversarial_weight: float = 0.001
    timesteps: int = 1000

    def __post_init__(self):
        if self.scale not in (2, 4) or self.patch % self.scale:
            raise ValueError("Le patch doit être divisible par le facteur 2 ou 4.")
        if min(self.patch, self.batch, self.epochs, self.width, self.blocks,
               self.repeats, self.accum) < 1 or self.lr <= 0 or self.workers < 0:
            raise ValueError("Vérifier les valeurs numériques de la configuration.")
        if self.warmup_epochs < 0 or self.lr_d <= 0 or min(
                self.perceptual_weight, self.adversarial_weight) < 0:
            raise ValueError("Vérifier le préchauffage et les coefficients du GAN.")


def make_loader(root: Path, config: Config, training: bool, device: torch.device) -> DataLoader:
    data = SRDataset(div2k_paths(root, "train" if training else "val"), config.scale,
                     config.patch, training, config.repeats if training else 1)
    return DataLoader(data, batch_size=config.batch, shuffle=training, num_workers=config.workers,
                      pin_memory=device.type == "cuda")


def save_checkpoint(path: Path, state: dict) -> None:
    partial = path.with_suffix(".pt.tmp")
    torch.save(state, partial)
    partial.replace(path)


@torch.inference_mode()
def validate(model: nn.Module, loader: DataLoader, config: Config, device: torch.device) -> float:
    model.eval()
    total = count = 0
    generator = torch.Generator(device=device).manual_seed(config.seed)
    for lr, hr, _ in loader:
        lr, hr = lr.to(device, non_blocking=True), hr.to(device, non_blocking=True)
        if isinstance(model, DiffusionSR):
            total += model.loss(lr, hr, generator).item() * len(lr)
        else:
            sr = model(lr).clamp_(0, 1)
            psnr, _ = fidelity(sr, hr, config.scale)
            total += psnr.sum().item()
        count += len(lr)
    return total / count


def train(config: Config, root: Path, out: Path, device: torch.device,
          resume: bool = False) -> list[dict]:
    seed_everything(config.seed)
    is_cuda = device.type == "cuda"
    amp = config.amp and is_cuda
    model = build_model(config.method, config.scale, config.width, config.blocks, config.timesteps).to(device)
    is_diffusion = isinstance(model, DiffusionSR)
    metric = "val_noise_mse" if is_diffusion else "val_psnr_y_db"
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    discriminator = None
    if config.method == "gan":
        discriminator = PatchDiscriminator().to(device)
        optimizer_d = torch.optim.Adam(discriminator.parameters(), lr=config.lr_d, betas=(0.9, 0.99))
    features = None
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    train_data = make_loader(root, config, True, device)
    val_data = make_loader(root, config, False, device)
    history = []
    first_epoch = 1
    out.mkdir(parents=True, exist_ok=True)
    if resume:
        saved = torch.load(out / "last.pt", map_location="cpu", weights_only=True)
        previous = Config(**saved["config"])
        if replace(previous, epochs=config.epochs) != config:
            raise ValueError("La configuration de reprise doit correspondre au checkpoint.")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        if discriminator is not None:
            discriminator.load_state_dict(saved["discriminator"])
            optimizer_d.load_state_dict(saved["optimizer_d"])
        scaler.load_state_dict(saved["scaler"])
        history, first_epoch = saved["history"], saved["epoch"] + 1
        for row in history:
            row.setdefault("train_d_loss", None)
    elif (out / "last.pt").exists():
        raise FileExistsError(f"{out}/last.pt existe déjà. Utiliser --resume ou un autre dossier.")
    for epoch in range(first_epoch, config.epochs + 1):
        seed_everything(config.seed + epoch)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        adversarial = discriminator is not None and epoch > config.warmup_epochs
        if adversarial:
            discriminator.train()
            optimizer_d.zero_grad(set_to_none=True)
            if features is None and config.perceptual_weight:
                features = AlexFeatures().to(device).eval()
        sync(device)
        if is_cuda:
            torch.cuda.reset_peak_memory_stats(device)
        start = perf_counter()
        total = total_d = count = 0
        batches = len(train_data)
        for index, (lr, hr, _) in enumerate(train_data):
            lr, hr = lr.to(device, non_blocking=True), hr.to(device, non_blocking=True)
            if index % config.accum == 0:
                group_samples = min(config.accum * config.batch,
                                    len(train_data.dataset) - index * config.batch)
            weight = len(lr) / group_samples
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp,
                                cache_enabled=not adversarial):
                if is_diffusion:
                    loss = model.loss(lr, hr)
                else:
                    sr = model(lr)
                    loss = nn.functional.l1_loss(sr, hr)
                if adversarial:
                    d_loss = discriminator_loss(discriminator(hr), discriminator(sr.detach()))
                    discriminator.requires_grad_(False)
                    adv_loss = generator_adversarial_loss(discriminator(sr))
                    discriminator.requires_grad_(True)
                    loss = loss + config.adversarial_weight * adv_loss
                    if features is not None:
                        loss = loss + config.perceptual_weight * features(sr.clamp(0, 1), hr)
            if adversarial:
                scaler.scale(d_loss * weight).backward()
                total_d += d_loss.detach().item() * len(lr)
            scaler.scale(loss * weight).backward()
            if (index + 1) % config.accum == 0 or index + 1 == batches:
                if adversarial:
                    scaler.step(optimizer_d)
                    optimizer_d.zero_grad(set_to_none=True)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            total += loss.detach().item() * len(lr)
            count += len(lr)
        sync(device)
        duration = perf_counter() - start
        validation = validate(model, val_data, config, device)
        peak = peak_mib(device)
        row = {"epoch": epoch, "train_loss": total / count, metric: validation,
               "train_d_loss": total_d / count if adversarial else None,
               "seconds": duration, "peak_vram_mib": peak}
        eligible = [r[metric] for r in history
                    if discriminator is None or r["epoch"] > config.warmup_epochs]
        scored = discriminator is None or adversarial
        improved = scored and (not eligible or
                               (validation < min(eligible) if is_diffusion else validation > max(eligible)))
        history.append(row)
        state = {"config": asdict(config), "model": model.state_dict(),
                 "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                 "history": history, "epoch": epoch}
        if discriminator is not None:
            state.update(discriminator=discriminator.state_dict(), optimizer_d=optimizer_d.state_dict())
            if epoch == config.warmup_epochs:
                save_checkpoint(out / "warmup.pt", state)
        if improved:
            save_checkpoint(out / "best.pt", state)
        save_checkpoint(out / "last.pt", state)
        write_csv(out / "history.csv", history)
        print(f"{config.method} ×{config.scale} {epoch}/{config.epochs} "
              f"loss={total / count:.5f} {metric}={validation:.4f} "
              f"{duration:.1f} s pic={peak} MiB", flush=True)
    return history


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--data-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, help="Par défaut checkpoints/<méthode>_x<facteur>.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    config = Config(**yaml.safe_load(args.config.read_text(encoding="utf-8")))
    overrides = {name: getattr(args, name) for name in ("epochs", "workers")
                 if getattr(args, name) is not None}
    config = replace(config, **overrides)
    device = device_for(args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    out = args.out or Path("checkpoints") / f"{config.method}_x{config.scale}"
    train(config, args.data_root, out, device, args.resume)


if __name__ == "__main__":
    main()
