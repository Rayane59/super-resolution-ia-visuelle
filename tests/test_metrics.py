from PIL import Image
import torch

from src.evaluate import evaluate
from src.metrics import fidelity, luminance


def test_identity_border_and_luminance():
    x = torch.rand(1, 3, 20, 20)
    modified = x.clone()
    modified[..., :2, :] = 0
    psnr, ssim = fidelity(x, modified, 2)
    assert torch.isinf(psnr).all()
    torch.testing.assert_close(ssim, torch.ones_like(ssim))
    assert fidelity(x, 1 - x, 2)[0].item() < 40
    torch.testing.assert_close(luminance(torch.ones_like(x)),
                               torch.full_like(x[:, :1], 235 / 255))


def test_bicubic_benchmark_writes_images(tmp_path):
    source = tmp_path / "input" / "Test"
    source.mkdir(parents=True)
    Image.new("RGB", (64, 64)).save(source / "image.png")
    rows = evaluate("bicubic", 4, source.parent, tmp_path / "out", torch.device("cpu"),
                    datasets=("Test",), warmup=0, repeats=1)
    assert len(rows) == 1 and rows[0]["parameters"] == 0
    assert rows[0]["peak_vram_mib"] is None and rows[0]["latency_ms"] > 0
    assert (tmp_path / "out/images/Test/x4/image/bicubic.png").is_file()
