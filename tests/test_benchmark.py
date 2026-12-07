from PIL import Image
import torch

from src.benchmark import benchmark
from src.models import build_model


def test_comparison_and_ablation_exports(tmp_path):
    torch.set_num_threads(1)
    root, out, weights = (tmp_path / name for name in ("data", "results", "checkpoints"))
    (root / "Set5").mkdir(parents=True)
    Image.new("RGB", (40, 40), (70, 80, 90)).save(root / "Set5" / "input.png")
    for method in ("cnn", "gan", "diffusion"):
        model = build_model(method, 2, 8, 1, 64)
        folder = weights / f"{method}_x2"
        folder.mkdir(parents=True)
        config = {"method": method, "scale": 2, "width": 8, "blocks": 1, "timesteps": 64}
        torch.save({"config": config, "model": model.state_dict()}, folder / "best.pt")
    result = benchmark(root, out, weights, torch.device("cpu"), 42, None,
                       ("Set5",), (2,), warmup=0, repeats=1)
    assert [r["method"] for r in result] == ["bicubic", "cnn", "gan", "diffusion"]
    assert len((out / "ablation_ddim.csv").read_text().splitlines()) == 4
    assert (out / "qualite_temps_ddim.png").stat().st_size > 0
    assert (out / "grilles/Set5/x2/input.png").stat().st_size > 0
