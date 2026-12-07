"""Regenerate the comparison, DDIM ablation and visual grids from held-out data."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import platform
from statistics import mean

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image
import torch

from .evaluate import METHODS, TEST_SETS, evaluate
from .metrics import PerceptualDistance
from .utils import device_for, write_csv


STEPS = (10, 25, 50)
DEFAULT_STEPS = 25


def aggregate(rows: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for row in rows:
        key = tuple(row[k] for k in ("dataset", "scale", "method", "ddim_steps"))
        groups[key].append(row)
    summaries = []
    for (dataset, scale, method, steps), group in groups.items():
        summary = {"dataset": dataset, "scale": scale, "method": method, "ddim_steps": steps,
                   "n": len(group)}
        for key in ("psnr_y_db", "ssim_y", "lpips", "latency_ms", "peak_vram_mib"):
            values = [row[key] for row in group if row[key] is not None]
            summary[key] = (max(values) if key == "peak_vram_mib" else mean(values)) if values else None
        summary["parameters"] = group[0]["parameters"]
        summaries.append(summary)
    return sorted(summaries, key=lambda r: (r["dataset"], r["scale"],
                                            METHODS.index(r["method"]), r["ddim_steps"]))


def markdown_table(rows: list[dict]) -> str:
    def display(value):
        if value is None or value == "":
            return "—"
        return f"{value:.4f}" if isinstance(value, float) else str(value)

    labels = ("Jeu", "×", "Méthode", "Pas DDIM", "N", "PSNR Y (dB)", "SSIM Y",
              "LPIPS ↓", "ms/image", "Pic VRAM (Mio)", "Paramètres")
    lines = ["| " + " | ".join(labels) + " |", "|" + "---|" * len(labels)]
    for row in rows:
        lines.append("| " + " | ".join(map(display, row.values())) + " |")
    return "\n".join(lines) + "\n"


def quality_plot(rows: list[dict], path: Path) -> None:
    metrics = [("psnr_y_db", "PSNR Y (dB) ↑"), ("ssim_y", "SSIM Y ↑")]
    if any(r["lpips"] is not None for r in rows):
        metrics.append(("lpips", "LPIPS ↓"))
    fig, plots = plt.subplots(1, len(metrics), figsize=(4 * len(metrics), 4.1), layout="constrained")
    for ax, (key, label) in zip(plots, metrics):
        groups = sorted({(r["dataset"], r["scale"]) for r in rows})
        for dataset, scale in groups:
            series = [r for r in rows if (r["dataset"], r["scale"]) == (dataset, scale)
                      and r[key] is not None]
            if not series:
                continue
            ax.plot([r["latency_ms"] for r in series], [r[key] for r in series], "o-",
                    label=f"{dataset} ×{scale}")
            for r in series:
                ax.annotate(str(r["ddim_steps"]), (r["latency_ms"], r[key]),
                            xytext=(3, 4), textcoords="offset points", fontsize=8)
        ax.set(xlabel="Latence moyenne (ms/image)", ylabel=label)
        ax.grid(alpha=0.3)
    plots[0].legend(fontsize=8)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def comparison_grid(folder: Path, scale: int, path: Path, title: str) -> None:
    variants = [("lr", "LR (pixels visibles)"), ("bicubic", "Bicubique"), ("cnn", "CNN"),
                ("gan", "GAN"), (f"diffusion_{DEFAULT_STEPS}", f"Diffusion {DEFAULT_STEPS} pas"),
                ("hr", "HR de référence")]
    with Image.open(folder / "hr.png") as reference:
        size = reference.size
    width, height = size
    side = min(96, width, height)
    side -= side % scale
    x, y = ((width - side) // (2 * scale) * scale, (height - side) // (2 * scale) * scale)
    fig, axes = plt.subplots(2, len(variants), figsize=(14, 5.3), layout="constrained")
    for col, (filename, label) in enumerate(variants):
        with Image.open(folder / f"{filename}.png") as source:
            image = source.resize(size, Image.Resampling.NEAREST) if filename == "lr" else source.copy()
        top, bottom = axes[:, col]
        top.imshow(image)
        top.add_patch(Rectangle((x, y), side, side, fill=False, edgecolor="#00d6ff", linewidth=1.4))
        top.set_title(label, fontsize=10)
        bottom.imshow(image.crop((x, y, x + side, y + side)), interpolation="nearest")
        for ax in (top, bottom):
            ax.axis("off")
    fig.suptitle(title)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def benchmark(root: Path, out: Path, checkpoints: Path, device: torch.device, seed: int,
              perceptual: PerceptualDistance | None, datasets: tuple[str, ...] = TEST_SETS,
              scales: tuple[int, ...] = (2, 4), warmup: int = 2, repeats: int = 3) -> list[dict]:
    weights = {(method, scale): checkpoints / f"{method}_x{scale}" / "best.pt"
               for method in METHODS if method != "bicubic" for scale in scales}
    missing = [str(p) for p in weights.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError("Checkpoints manquants : " + ", ".join(missing))
    rows = []
    metadata = {}
    for scale in scales:
        for method in METHODS:
            checkpoint = weights.get((method, scale))
            if checkpoint:
                state = torch.load(checkpoint, map_location="cpu", weights_only=True)
                with checkpoint.open("rb") as source:
                    digest = hashlib.file_digest(source, "sha256").hexdigest()
                metadata[f"{method}_x{scale}"] = {
                    "sha256": digest,
                    "selected_epoch": state.get("epoch"), "config": state["config"],
                }
                del state
            for steps in (STEPS if method == "diffusion" else (DEFAULT_STEPS,)):
                print(f"Évaluation {method} ×{scale}" +
                      (f", {steps} pas" if method == "diffusion" else ""), flush=True)
                rows.extend(evaluate(method, scale, root, out, device, checkpoint, datasets,
                                     perceptual, warmup, repeats, seed, steps))
    summary = aggregate(rows)
    main = [r for r in summary if r["ddim_steps"] in ("", DEFAULT_STEPS)]
    ablation = [r for r in summary if r["method"] == "diffusion"]
    write_csv(out / "par_image.csv", rows)
    write_csv(out / "comparatif.csv", main)
    write_csv(out / "ablation_ddim.csv", ablation)
    (out / "comparatif.md").write_text(markdown_table(main), encoding="utf-8")
    (out / "ablation_ddim.md").write_text(markdown_table(ablation), encoding="utf-8")
    hardware = torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor()
    (out / "protocole.json").write_text(json.dumps({
        "device": str(device), "hardware": hardware, "torch": torch.__version__,
        "seed": seed, "warmup": warmup, "repeats": repeats, "datasets": datasets,
        "lpips": "alex" if perceptual is not None else None, "checkpoints": metadata,
    }, indent=2), encoding="utf-8")
    quality_plot(ablation, out / "qualite_temps_ddim.png")
    image_keys = {(r["dataset"], r["scale"], r["image"]) for r in rows}
    for dataset, scale, image in sorted(image_keys):
        relative = Path(dataset) / f"x{scale}" / image
        comparison_grid(out / "images" / relative, scale,
                        (out / "grilles" / relative).with_suffix(".png"),
                        f"{dataset} · ×{scale} · {image}")
    return main


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, default=Path("results/evaluation"))
    parser.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-lpips", action="store_true", help="Réservé au test de fumée.")
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = device_for(args.device)
    perceptual = None if args.skip_lpips else PerceptualDistance()
    benchmark(args.root, args.out, args.checkpoints, device, args.seed, perceptual)


if __name__ == "__main__":
    main()
