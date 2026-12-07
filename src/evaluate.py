"""Evaluate a model on Set5 and Set14 at a fixed scale."""
import argparse
import json
from pathlib import Path
import platform

import torch

from .datasets import SRDataset, image_paths, tensor_image
from .inference import load_model, measure, predictor
from .metrics import PerceptualDistance, fidelity
from .utils import device_for, seed_everything, write_csv


METHODS = ("bicubic", "cnn", "gan", "diffusion")
TEST_SETS = ("Set5", "Set14")


def evaluate(method: str, scale: int, root: Path, out: Path, device: torch.device,
             checkpoint: Path | None = None, datasets: tuple[str, ...] = TEST_SETS,
             perceptual: PerceptualDistance | None = None, warmup: int = 2,
             repeats: int = 3, seed: int = 42, ddim_steps: int = 25) -> list[dict]:
    seed_everything(seed)
    model = load_model(method, scale, device, checkpoint)
    predict = predictor(model, ddim_steps, seed)
    tag = f"{method}_{ddim_steps}" if method == "diffusion" else method
    parameters = sum(p.numel() for p in model.parameters())
    results = []
    for name in datasets:
        data = SRDataset(image_paths(root / name), scale)
        for lr, hr, image in data:
            sr, latency, vram = measure(predict, lr.unsqueeze(0).to(device), warmup, repeats)
            sr, hr = sr.float().cpu(), hr.unsqueeze(0)
            psnr, ssim = fidelity(sr, hr, scale)
            results.append({
                "dataset": name, "image": image, "method": method, "scale": scale,
                "ddim_steps": ddim_steps if method == "diffusion" else "",
                "psnr_y_db": psnr.item(), "ssim_y": ssim.item(),
                "lpips": perceptual(sr, hr).item() if perceptual is not None else None,
                "latency_ms": latency, "peak_vram_mib": vram,
                "parameters": parameters,
            })
            folder = out / "images" / name / f"x{scale}" / image
            folder.mkdir(parents=True, exist_ok=True)
            tensor_image(lr).save(folder / "lr.png")
            tensor_image(hr[0]).save(folder / "hr.png")
            tensor_image(sr[0]).save(folder / f"{tag}.png")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=METHODS, default="bicubic")
    parser.add_argument("--scale", type=int, choices=(2, 4), required=True)
    parser.add_argument("--root", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, default=Path("results/baseline"))
    parser.add_argument("--datasets", nargs="+", default=TEST_SETS)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--steps", type=int, default=25, help="Nombre de pas DDIM.")
    parser.add_argument("--skip-lpips", action="store_true", help="Test technique sans réseau LPIPS.")
    args = parser.parse_args()
    device = device_for(args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    perceptual = None if args.skip_lpips else PerceptualDistance()
    rows = evaluate(args.method, args.scale, args.root, args.out, device,
                    args.checkpoint, args.datasets, perceptual, args.warmup, args.repeats,
                    args.seed, args.steps)
    stem = f"{args.method}_x{args.scale}"
    if args.method == "diffusion":
        stem += f"_ddim{args.steps}"
    write_csv(args.out / f"{stem}.csv", rows)
    hardware = torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor()
    (args.out / f"{stem}.json").write_text(json.dumps({
        **vars(args), "device": str(device), "hardware": hardware, "torch": torch.__version__,
    }, default=str, indent=2), encoding="utf-8")
    print(f"{len(rows)} images écrites dans {args.out / (stem + '.csv')}")


if __name__ == "__main__":
    main()
