"""Patch discriminator for the residual SR generator."""
from torch import Tensor, nn


class PatchDiscriminator(nn.Module):
    def __init__(self, width: int = 32):
        super().__init__()
        layers = []
        channels = 3
        for index, filters in enumerate((width, width * 2, width * 3)):
            layers.append(nn.Conv2d(channels, filters, 3, stride=2, padding=1))
            if index:
                layers.append(nn.GroupNorm(8, filters))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            channels = filters
        layers.append(nn.Conv2d(channels, 1, 3, padding=1))
        self.layers = nn.Sequential(*layers)

    def forward(self, image: Tensor) -> Tensor:
        return self.layers(image * 2 - 1)
