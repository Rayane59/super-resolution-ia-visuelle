"""Offline tests for the four-model UI. Real checkpoints are not needed."""
import pytest
from PIL import Image
import torch

from demo import comparison
from demo.app import Demo
from src.inference import Bicubic


@pytest.fixture
def demo(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    monkeypatch.setattr(comparison, "SAMPLE", tmp_path / "original.png")
    app = Demo(tmp_path, torch.device("cpu"), {})
    app.get_model = lambda method, scale: Bicubic(scale)
    return app


@pytest.mark.parametrize("scale", [2, 4])
def test_four_results_with_hr(demo, scale, monkeypatch):
    seen = []
    demo.get_model = lambda method, factor: seen.append((method, factor)) or Bicubic(factor)
    monkeypatch.setattr(comparison, "perceptual_model", lambda: lambda sr, hr: (sr - hr).abs().mean())
    hr = Image.new("RGB", (40, 32), "white")
    report = comparison.compare(demo, None, hr, scale, 25)
    assert seen == [(name, scale) for name in ("bicubic", "cnn", "gan", "diffusion")]
    assert all(row.image.size == hr.size and row.ms >= 0 for row in report.rows)
    assert all(row.ssim == pytest.approx(1) and row.lpips == 0 for row in report.rows)
    assert report.has_reference and not report.warnings
    assert "∞" in report.table() and "Écart LR" not in report.table()


def test_missing_reference_does_not_invent_scores(demo):
    lr = Image.new("RGB", (17, 13), "navy")
    report = comparison.compare(demo, lr, None, 4, 25)
    assert not report.has_reference and "Écart LR" in report.table()
    assert all(r.lpips is r.psnr is r.ssim is None for r in report.rows)
    assert all(r.image.size == (68, 52) and r.lr_error == 0 for r in report.rows)


def test_known_sample_requires_pixel_match(demo):
    Image.new("RGB", (64, 64), "red").save(comparison.SAMPLE)
    lr, hr = comparison.sample(4)
    assert comparison.prepare_pair(lr, None, 4)[1] == hr
    lr.putpixel((0, 0), (0, 0, 0))
    assert comparison.prepare_pair(lr, None, 4)[1] is None


def test_missing_weights_and_lpips_leave_other_results(demo, monkeypatch):
    def missing():
        raise FileNotFoundError("AlexNet <missing>")

    monkeypatch.setattr(comparison, "perceptual_model", missing)
    demo.get_model = demo._load
    report = comparison.compare(demo, None, Image.new("RGB", (32, 32)), 2, 25)
    assert report.rows[0].ssim is not None and report.rows[0].lpips is None
    assert all(r.image is None and r.ms is None for r in report.rows[1:])
    assert len(report.warnings) == 4
    assert "&lt;missing&gt;" in report.table() and "<missing>" not in report.table()


@pytest.mark.parametrize("lr,hr,scale,steps,reason", [
    (None, None, 4, 25, "Ajoutez"),
    ((32, 32), (100, 100), 4, 25, "128 × 128"),
    ((257, 12), None, 4, 25, "256 px"),
    (None, (1028, 16), 4, 25, "1024 px"),
    (None, (31, 32), 2, 25, "divisibles"),
    ((2, 12), None, 2, 25, "au moins"),
    ((8, 8), None, 3, 25, "facteur"),
    ((8, 8), None, 2, 51, "DDIM"),
])
def test_invalid_inputs(demo, lr, hr, scale, steps, reason):
    with pytest.raises(ValueError, match=reason):
        comparison.compare(demo, Image.new("RGB", lr) if lr else None,
                           Image.new("RGB", hr) if hr else None, scale, steps)
