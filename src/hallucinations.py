"""Write error maps and rank test patches for human inspection."""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from PIL import Image
import torch

from .benchmark import DEFAULT_STEPS
from .datasets import image_tensor
from .evaluate import METHODS
from .metrics import PerceptualDistance, fidelity, luminance
from .utils import write_csv


FIELDS = ("dataset", "image", "method", "scale", "x", "y", "width", "height", "psnr_y_db",
          "ssim_y", "lpips", "mae_rgb", "grad_diff", "added_structure", "lost_structure",
          "category_suggested", "category_reviewed", "description", "figure")


def error_maps(sr: torch.Tensor, hr: torch.Tensor) -> tuple[torch.Tensor, ...]:
    residual = (sr - hr).abs().mean(0)
    y_sr, y_hr = (luminance(img.unsqueeze(0))[0, 0] for img in (sr, hr))
    grad_sr = torch.stack(torch.gradient(y_sr))
    grad_hr = torch.stack(torch.gradient(y_hr))
    delta = (grad_sr - grad_hr).norm(dim=0)
    magnitude_sr, magnitude_hr = grad_sr.norm(dim=0), grad_hr.norm(dim=0)
    added = (magnitude_sr - magnitude_hr).clamp_min(0) * (magnitude_hr < 0.025)
    lost = (magnitude_hr - magnitude_sr).clamp_min(0)
    return residual, delta, added, lost


def locations(length: int, size: int) -> list[int]:
    return sorted({*range(0, length - size + 1, max(1, size // 2)), length - size})


def patch_scores(sr: torch.Tensor, hr: torch.Tensor, maps: tuple[torch.Tensor, ...],
                 scale: int, size: int, perceptual: PerceptualDistance | None) -> list[dict]:
    height, width = hr.shape[-2:]
    pw, ph = min(size, width), min(size, height)
    if min(pw, ph) <= 2 * scale:
        return []
    coords = [(x, y) for y in locations(height, ph) for x in locations(width, pw)]
    scores = []
    for start in range(0, len(coords), 12):
        batch = coords[start:start + 12]
        crops = [torch.stack([t[:, y:y + ph, x:x + pw] for x, y in batch]) for t in (sr, hr)]
        psnr, ssim = fidelity(*crops, border=scale)
        lpips = perceptual(*crops).tolist() if perceptual is not None else [None] * len(batch)
        for i, (x, y) in enumerate(batch):
            mae, delta, added, lost = [m[y:y + ph, x:x + pw].mean().item() for m in maps]
            scores.append({"x": x, "y": y, "width": pw, "height": ph,
                           "psnr_y_db": psnr[i].item(), "ssim_y": ssim[i].item(), "lpips": lpips[i],
                           "mae_rgb": mae, "grad_diff": delta, "added_structure": added,
                           "lost_structure": lost})
    return scores


def select_candidates(scores: list[dict], limit: int) -> list[dict]:
    if not scores:
        return []
    n = len(scores)

    def percentile(key, q):
        return sorted(r[key] for r in scores)[round((n - 1) * q)]

    perceptual_threshold = percentile("lpips", 0.35) if scores[0]["lpips"] is not None else None
    psnr_limit, ssim_limit = percentile("psnr_y_db", 0.35), percentile("ssim_y", 0.35)
    added_limit = max(0.0015, percentile("added_structure", 0.85))
    lost_limit = max(0.006, percentile("lost_structure", 0.9))
    collected = []
    for row in scores:
        disagreement = (perceptual_threshold is not None and row["lpips"] <= perceptual_threshold
                        and (row["psnr_y_db"] <= psnr_limit or row["ssim_y"] <= ssim_limit)
                        and row["mae_rgb"] > 0.005)
        if row["added_structure"] >= added_limit:
            category = "texture ou bord ajouté"
            rank = 2 + row["added_structure"]
        elif disagreement:
            category = "écart perceptuel et pixel"
            rank = 1 + row["grad_diff"]
        elif row["lost_structure"] >= lost_limit:
            category = "sur-lissage"
            rank = row["lost_structure"]
        else:
            continue
        collected.append((rank, {**row, "category_suggested": category}))
    selected = []
    for _, patch in sorted(collected, key=lambda r: r[0], reverse=True):
        if any(abs(patch["x"] - old["x"]) < patch["width"] / 2 and
               abs(patch["y"] - old["y"]) < patch["height"] / 2 for old in selected):
            continue
        selected.append(patch)
        if len(selected) == limit:
            break
    return selected


def save_case(path: Path, sr: torch.Tensor, hr: torch.Tensor, maps: tuple[torch.Tensor, ...],
              patch: dict) -> None:
    x, y, w, h = (patch[key] for key in ("x", "y", "width", "height"))
    region = (slice(y, y + h), slice(x, x + w))
    fig, axes = plt.subplots(1, 5, figsize=(10, 2.65), layout="constrained")
    for ax, img, label in zip(axes[:2], (hr, sr), ("HR", "SR")):
        ax.imshow(img[:, region[0], region[1]].permute(1, 2, 0).numpy(),
                  interpolation="nearest")
        ax.set_title(label)
    for ax, img, label, cap in zip(axes[2:], maps[:3],
                                   ("Erreur RGB", "Écart de gradient", "Gradient ajouté"),
                                   (0.25, 0.20, 0.20)):
        plot = ax.imshow(img[region].numpy(), vmin=0, vmax=cap, cmap="magma",
                         interpolation="nearest")
        ax.set_title(label)
        fig.colorbar(plot, ax=ax, shrink=0.57, ticks=(0, cap))
    for ax in axes:
        ax.axis("off")
    fig.savefig(path, dpi=135)
    plt.close(fig)


def read_tensor(path: Path) -> torch.Tensor:
    with Image.open(path) as img:
        return image_tensor(img)


def catalogue(source: Path, out: Path, size: int, limit: int,
              perceptual: PerceptualDistance | None) -> list[dict]:
    if size < 16 or limit < 1:
        raise ValueError("Il faut des patches de 16 pixels minimum et au moins un cas par image.")
    reference_paths = sorted((source / "images").glob("*/*/*/hr.png"))
    if not reference_paths:
        raise FileNotFoundError(f"Aucune sortie HR trouvée sous {source / 'images'}.")
    reviews = {}
    existing = out / "catalogue.csv"
    if existing.is_file():
        import csv

        with existing.open(encoding="utf-8", newline="") as file:
            reviews = {r["figure"]: r for r in csv.DictReader(file)}
    rows = []
    for reference in reference_paths:
        dataset, scale_name, image = reference.parent.parts[-3:]
        scale = int(scale_name[1:])
        hr = read_tensor(reference)
        for method in METHODS:
            variant = f"{method}_{DEFAULT_STEPS}" if method == "diffusion" else method
            predicted = reference.with_name(f"{variant}.png")
            if not predicted.is_file():
                continue
            sr = read_tensor(predicted)
            maps = error_maps(sr, hr)
            relative = Path(dataset) / scale_name / image / method
            folder = out / relative
            folder.mkdir(parents=True, exist_ok=True)
            for score_map, name, cap in zip(maps[:3], ("erreur_rgb", "ecart_gradient", "gradient_ajoute"),
                                            (0.25, 0.20, 0.20)):
                plt.imsave(folder / f"{name}.png", score_map.numpy(), cmap="magma", vmin=0, vmax=cap)
            scores = patch_scores(sr, hr, maps, scale, size, perceptual)
            for patch in select_candidates(scores, limit):
                filename = f"patch_{patch['x']}_{patch['y']}.png"
                save_case(folder / filename, sr, hr, maps, patch)
                figure = (relative / filename).as_posix()
                previous = reviews.get(figure, {})
                rows.append({"dataset": dataset, "image": image, "method": method, "scale": scale,
                             **patch, "category_reviewed": previous.get("category_reviewed", ""),
                             "description": previous.get("description", ""), "figure": figure})
    write_csv(out / "catalogue.csv", rows, FIELDS)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("results/evaluation"))
    parser.add_argument("--out", type=Path, default=Path("results/hallucinations"))
    parser.add_argument("--patch", type=int, default=64)
    parser.add_argument("--max-per-image", type=int, default=2)
    parser.add_argument("--skip-lpips", action="store_true", help="Réservé au test de fumée.")
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    distance = None if args.skip_lpips else PerceptualDistance()
    rows = catalogue(args.source, args.out, args.patch, args.max_per_image, distance)
    print(f"{len(rows)} candidats dans {args.out / 'catalogue.csv'}")


if __name__ == "__main__":
    main()
