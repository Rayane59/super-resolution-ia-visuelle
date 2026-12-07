"""Conditional residual diffusion with compact U-Net and deterministic DDIM."""
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class TimeBlock(nn.Module):
    def __init__(self, in_channels: int, channels: int, time_channels: int):
        super().__init__()
        self.first = nn.Conv2d(in_channels, channels, 3, padding=1)
        self.second = nn.Conv2d(channels, channels, 3, padding=1)
        self.norm1 = nn.GroupNorm(8, channels)
        self.norm2 = nn.GroupNorm(8, channels)
        self.time = nn.Linear(time_channels, channels)
        self.skip = nn.Identity() if in_channels == channels else nn.Conv2d(in_channels, channels, 1)

    def forward(self, x: Tensor, time: Tensor) -> Tensor:
        hidden = self.norm1(self.first(x)) + self.time(time)[..., None, None]
        return self.skip(x) + self.norm2(self.second(F.silu(hidden)))


class SmallUNet(nn.Module):
    def __init__(self, width: int, blocks: int):
        super().__init__()
        time_width = width * 4
        frequency = torch.exp(-math.log(10000) * torch.arange(width // 2) / (width // 2 - 1))
        self.register_buffer("frequency", frequency)
        self.time = nn.Sequential(nn.Linear(width, time_width), nn.SiLU(),
                                  nn.Linear(time_width, time_width))
        self.enc1 = TimeBlock(6, width, time_width)
        self.enc2 = TimeBlock(width, width * 2, time_width)
        self.middle = nn.ModuleList(TimeBlock(width * 2, width * 2, time_width)
                                    for _ in range(blocks))
        self.dec2 = TimeBlock(width * 4, width * 2, time_width)
        self.dec1 = TimeBlock(width * 3, width, time_width)
        self.output = nn.Conv2d(width, 3, 3, padding=1)

    def forward(self, noisy: Tensor, condition: Tensor, steps: Tensor) -> Tensor:
        phase = steps.float()[:, None] * self.frequency
        time = self.time(torch.cat((phase.sin(), phase.cos()), dim=-1))
        e1 = self.enc1(torch.cat((noisy, condition), dim=1), time)
        e2 = self.enc2(F.avg_pool2d(e1, 2, ceil_mode=True), time)
        middle = F.avg_pool2d(e2, 2, ceil_mode=True)
        for block in self.middle:
            middle = block(middle, time)
        middle = F.interpolate(middle, e2.shape[-2:], mode="nearest")
        d2 = self.dec2(torch.cat((middle, e2), dim=1), time)
        d2 = F.interpolate(d2, e1.shape[-2:], mode="nearest")
        return self.output(F.silu(self.dec1(torch.cat((d2, e1), dim=1), time)))


class DiffusionSR(nn.Module):
    def __init__(self, scale: int, width: int, blocks: int, timesteps: int = 1000):
        super().__init__()
        if width < 8 or width % 8 or timesteps < 2:
            raise ValueError("La largeur doit être multiple de 8 et le calendrier doit avoir au moins 2 pas.")
        self.scale = scale
        self.unet = SmallUNet(width, blocks)
        t = torch.linspace(0, 1, timesteps + 1, dtype=torch.float64)
        cosine = torch.cos((t + 0.008) / 1.008 * math.pi / 2).square()
        beta = (1 - cosine[1:] / cosine[:-1]).clamp(0.0001, 0.999)
        self.register_buffer("alphas", (1 - beta).cumprod(0).float())

    def condition(self, lr: Tensor) -> Tensor:
        return F.interpolate(lr, scale_factor=self.scale, mode="bicubic",
                             align_corners=False).clamp(0, 1) * 2 - 1

    def loss(self, lr: Tensor, hr: Tensor, generator: torch.Generator | None = None) -> Tensor:
        cond = self.condition(lr)
        target = hr * 2 - 1 - cond
        times = torch.randint(len(self.alphas), (len(lr),), device=lr.device, generator=generator)
        noise = torch.randn(target.shape, device=lr.device, generator=generator)
        alpha = self.alphas[times][:, None, None, None]
        noisy = alpha.sqrt() * target + (1 - alpha).sqrt() * noise
        return F.mse_loss(self.unet(noisy, cond, times).float(), noise)

    @torch.inference_mode()
    def forward(self, lr: Tensor, steps: int = 25, seed: int = 42) -> Tensor:
        if not 2 <= steps <= len(self.alphas):
            raise ValueError(f"DDIM exige de 2 à {len(self.alphas)} pas.")
        cond = self.condition(lr)
        generator = torch.Generator(device=lr.device).manual_seed(seed)
        noisy = torch.randn(cond.shape, device=lr.device, generator=generator)
        schedule = torch.linspace(len(self.alphas) - 1, 0, steps).round().long().tolist()
        for i, current in enumerate(schedule):
            times = torch.full((len(lr),), current, device=lr.device, dtype=torch.long)
            alpha = self.alphas[current]
            predicted_noise = self.unet(noisy, cond, times).float()
            estimate = ((noisy - (1 - alpha).sqrt() * predicted_noise) / alpha.sqrt()).clamp(-2, 2)
            if i < steps - 1:
                next_alpha = self.alphas[schedule[i + 1]]
                corrected_noise = (noisy - alpha.sqrt() * estimate) / (1 - alpha).sqrt()
                noisy = next_alpha.sqrt() * estimate + (1 - next_alpha).sqrt() * corrected_noise
        return ((estimate + cond + 1) / 2).clamp(0, 1)
