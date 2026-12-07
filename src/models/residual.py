"""Compact residual super-resolution network in LR space."""
from torch import Tensor, nn
from torch.nn import functional as F


class ResidualBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv2d(channels, channels, 3, padding=1),
                                    nn.ReLU(inplace=True),
                                    nn.Conv2d(channels, channels, 3, padding=1))

    def forward(self, x: Tensor) -> Tensor:
        return x + 0.1 * self.layers(x)


class ResidualSR(nn.Module):
    def __init__(self, scale: int, width: int = 48, blocks: int = 6):
        super().__init__()
        self.scale = scale
        self.head = nn.Conv2d(3, width, 3, padding=1)
        self.body = nn.Sequential(*(ResidualBlock(width) for _ in range(blocks)),
                                  nn.Conv2d(width, width, 3, padding=1))
        self.tail = nn.Sequential(nn.Conv2d(width, 3 * scale**2, 3, padding=1),
                                  nn.PixelShuffle(scale))

    def forward(self, lr: Tensor) -> Tensor:
        skip = F.interpolate(lr, scale_factor=self.scale, mode="bicubic", align_corners=False)
        feature = self.head(lr)
        return skip + self.tail(feature + self.body(feature))
