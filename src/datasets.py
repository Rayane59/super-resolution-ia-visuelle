"""Lazy RGB super-resolution pairs from high-resolution files."""
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset


def image_tensor(image: Image.Image) -> Tensor:
    array = np.array(image.convert("RGB"), dtype=np.uint8, copy=True)
    return torch.from_numpy(array).permute(2, 0, 1).float().div_(255)


def tensor_image(tensor: Tensor) -> Image.Image:
    array = tensor.detach().cpu().clamp(0, 1).mul(255).round()
    return Image.fromarray(array.to(torch.uint8).permute(1, 2, 0).numpy())


def image_paths(root: Path) -> list[Path]:
    paths = sorted(p for p in root.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"})
    if not paths:
        raise ValueError(f"Aucune image dans {root}")
    return paths


def div2k_paths(root: Path, split: str) -> list[Path]:
    manifest = json.loads((root / "div2k_split.json").read_text(encoding="utf-8"))
    return [root / "DIV2K" / split / name for name in manifest[split]]


class SRDataset(Dataset):
    """Sample random augmented patches, center patches, or intact mod-cropped images."""

    def __init__(self, paths: list[Path], scale: int, patch: int | None = None,
                 training: bool = False, repeats: int = 1):
        if scale not in (2, 4) or (patch is not None and (patch < scale or patch % scale)):
            raise ValueError("Facteur ×2/×4 et taille de patch divisible par ce facteur requis.")
        if not paths or repeats < 1 or (training and patch is None):
            raise ValueError("Le dataset doit contenir des images et l’entraînement exige un patch.")
        self.paths = paths
        self.scale = scale
        self.patch = patch
        self.training = training
        self.repeats = repeats

    def __len__(self) -> int:
        return len(self.paths) * self.repeats

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor, str]:
        if not -len(self) <= index < len(self):
            raise IndexError(index)
        path = self.paths[index % len(self.paths)]
        with Image.open(path) as source:
            width, height = source.size
            if self.patch is None:
                right, bottom = width - width % self.scale, height - height % self.scale
                if min(right, bottom) == 0:
                    raise ValueError(f"Image trop petite pour ×{self.scale} : {path}")
                hr = source.crop((0, 0, right, bottom)).convert("RGB")
            else:
                size = self.patch
                if min(width, height) < size:
                    raise ValueError(f"Image trop petite pour un patch de {size} : {path}")
                if self.training:
                    x = int(torch.randint(width - size + 1, ()).item())
                    y = int(torch.randint(height - size + 1, ()).item())
                else:
                    x, y = (width - size) // 2, (height - size) // 2
                hr = source.crop((x, y, x + size, y + size)).convert("RGB")
        if self.training:
            for operation in (Image.Transpose.FLIP_LEFT_RIGHT, Image.Transpose.FLIP_TOP_BOTTOM,
                              Image.Transpose.TRANSPOSE):
                if bool(torch.randint(2, ()).item()):
                    hr = hr.transpose(operation)
        lr = hr.resize((hr.width // self.scale, hr.height // self.scale), Image.Resampling.BICUBIC)
        return image_tensor(lr), image_tensor(hr), path.stem
