from torch import nn

from .diffusion import DiffusionSR
from .residual import ResidualSR


def build_model(method: str, scale: int, width: int, blocks: int,
                timesteps: int = 1000) -> nn.Module:
    if method in ("cnn", "gan"):
        return ResidualSR(scale, width, blocks)
    if method == "diffusion":
        return DiffusionSR(scale, width, blocks, timesteps)
    raise ValueError(f"Méthode entraînable inconnue : {method}")
