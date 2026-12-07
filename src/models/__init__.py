from torch import nn

from .residual import ResidualSR


def build_model(method: str, scale: int, width: int, blocks: int) -> nn.Module:
    if method == "cnn":
        return ResidualSR(scale, width, blocks)
    raise ValueError(f"Méthode entraînable inconnue : {method}")
