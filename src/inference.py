"""Shared model loading and synchronized inference measurements."""
from collections.abc import Callable
from pathlib import Path
from time import perf_counter

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .utils import peak_mib, sync


class Bicubic(nn.Module):
    def __init__(self, scale: int):
        super().__init__()
        self.scale = scale

    def forward(self, lr: Tensor) -> Tensor:
        return F.interpolate(lr, scale_factor=self.scale, mode="bicubic", align_corners=False)


def load_model(method: str, scale: int, device: torch.device,
               checkpoint: Path | None = None) -> nn.Module:
    if method != "bicubic":
        raise ValueError(f"Méthode inconnue : {method}")
    return Bicubic(scale).to(device).eval()


@torch.inference_mode()
def measure(predict: Callable[[Tensor], Tensor], lr: Tensor, warmup: int = 2,
            repeats: int = 3) -> tuple[Tensor, float, float | None]:
    if warmup < 0 or repeats < 1:
        raise ValueError("Il faut au moins une répétition et un échauffement positif ou nul.")
    device = lr.device
    for _ in range(warmup):
        predict(lr)
    sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    for i in range(repeats):
        sr = predict(lr).clamp_(0, 1)
        if i < repeats - 1:
            del sr
    sync(device)
    return sr, (perf_counter() - start) * 1000 / repeats, peak_mib(device)
