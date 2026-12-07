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
from .metrics import fidelity
from .models import build_model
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

    def __post_init__(self):
        if self.scale not in (2, 4) or self.patch % self.scale:
            raise ValueError("Le patch doit être divisible par le facteur 2 ou 4.")
        if min(self.patch, self.batch, self.epochs, self.width, self.blocks,
               self.repeats, self.accum) < 1 or self.lr <= 0 or self.workers < 0:
            raise ValueError("Vérifier les valeurs numériques de la configuration.")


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
    for lr, hr, _ in loader:
        sr = model(lr.to(device, non_blocking=True)).clamp_(0, 1)
        psnr, _ = fidelity(sr, hr.to(device, non_blocking=True), config.scale)
        total += psnr.sum().item()
        count += len(lr)
    return total / count


def train(config: Config, root: Path, out: Path, device: torch.device,
          resume: bool = False) -> list[dict]:
    seed_everything(config.seed)
    is_cuda = device.type == "cuda"
    amp = config.amp and is_cuda
    model = build_model(config.method, config.scale, config.width, config.blocks).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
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
        scaler.load_state_dict(saved["scaler"])
        history, first_epoch = saved["history"], saved["epoch"] + 1
    elif (out / "last.pt").exists():
        raise FileExistsError(f"{out}/last.pt existe déjà. Utiliser --resume ou un autre dossier.")
    for epoch in range(first_epoch, config.epochs + 1):
        seed_everything(config.seed + epoch)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        sync(device)
        if is_cuda:
            torch.cuda.reset_peak_memory_stats(device)
        start = perf_counter()
        total = count = 0
        batches = len(train_data)
        for index, (lr, hr, _) in enumerate(train_data):
            lr, hr = lr.to(device, non_blocking=True), hr.to(device, non_blocking=True)
            if index % config.accum == 0:
                group_samples = min(config.accum * config.batch,
                                    len(train_data.dataset) - index * config.batch)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                loss = nn.functional.l1_loss(model(lr), hr)
            scaler.scale(loss * (len(lr) / group_samples)).backward()
            if (index + 1) % config.accum == 0 or index + 1 == batches:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            total += loss.detach().item() * len(lr)
            count += len(lr)
        sync(device)
        duration = perf_counter() - start
        validation = validate(model, val_data, config, device)
        peak = peak_mib(device)
        row = {"epoch": epoch, "train_loss": total / count, "val_psnr_y_db": validation,
               "seconds": duration, "peak_vram_mib": peak}
        improved = not history or validation > max(r["val_psnr_y_db"] for r in history)
        history.append(row)
        state = {"config": asdict(config), "model": model.state_dict(),
                 "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                 "history": history, "epoch": epoch}
        if improved:
            save_checkpoint(out / "best.pt", state)
        save_checkpoint(out / "last.pt", state)
        write_csv(out / "history.csv", history)
        print(f"{config.method} ×{config.scale} {epoch}/{config.epochs} "
              f"loss={total / count:.5f} val_PSNR_Y={validation:.3f} dB "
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
