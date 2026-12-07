"""Luminance fidelity and RGB perceptual distance."""
import torch
from torch import Tensor, nn
from torch.nn import functional as F


def luminance(rgb: Tensor) -> Tensor:
    """BT.601 studio-range Y in units of 1/255."""
    weights = rgb.new_tensor([65.481, 128.553, 24.966]).view(1, 3, 1, 1)
    return ((rgb * weights).sum(dim=1, keepdim=True) + 16) / 255


def fidelity(sr: Tensor, hr: Tensor, border: int) -> tuple[Tensor, Tensor]:
    """Return per-image Y PSNR and Gaussian-window SSIM after border shaving."""
    if sr.shape != hr.shape or border < 0 or min(hr.shape[-2:]) <= 2 * border:
        raise ValueError("Dimensions incompatibles pour PSNR/SSIM.")
    sr, hr = luminance(sr.float()), luminance(hr.float())
    if border:
        sr, hr = (x[..., border:-border, border:-border] for x in (sr, hr))
    mse = (sr - hr).square().mean(dim=(1, 2, 3))
    psnr = -10 * mse.log10()
    size = min(11, *sr.shape[-2:])
    size -= 1 - size % 2
    grid = torch.arange(size, device=sr.device, dtype=sr.dtype) - size // 2
    one_dim = (-(grid / 1.5).square() / 2).softmax(dim=0)
    window = torch.outer(one_dim, one_dim)[None, None]
    mu_sr, mu_hr = F.conv2d(sr, window), F.conv2d(hr, window)
    var_sr = (F.conv2d(sr.square(), window) - mu_sr.square()).clamp_min(0)
    var_hr = (F.conv2d(hr.square(), window) - mu_hr.square()).clamp_min(0)
    cov = F.conv2d(sr * hr, window) - mu_sr * mu_hr
    c1, c2 = 0.01**2, 0.03**2
    ssim = ((2 * mu_sr * mu_hr + c1) * (2 * cov + c2) /
            ((mu_sr.square() + mu_hr.square() + c1) * (var_sr + var_hr + c2)))
    return psnr, ssim.mean(dim=(1, 2, 3)).clamp(-1, 1)


class PerceptualDistance(nn.Module):
    """Official LPIPS weights, with minimum AlexNet/VGG input size."""

    def __init__(self, backbone: str = "alex"):
        super().__init__()
        import lpips

        self.network = lpips.LPIPS(net=backbone, verbose=False).eval().requires_grad_(False)

    @torch.inference_mode()
    def forward(self, sr: Tensor, hr: Tensor) -> Tensor:
        if min(sr.shape[-2:]) < 32:
            size = tuple(max(32, side) for side in sr.shape[-2:])
            sr, hr = (F.interpolate(x, size=size, mode="bilinear", align_corners=False)
                      for x in (sr, hr))
        return self.network(sr.float(), hr.float(), normalize=True).flatten()
