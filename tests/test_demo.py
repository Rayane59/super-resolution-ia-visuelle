import pytest
from PIL import Image
import torch

from demo.app import Demo, create_app
from demo.comparison import LABELS
from src.inference import Bicubic


def test_demo_bicubic_comparison_and_missing_checkpoint(tmp_path):
    torch.set_num_threads(1)
    demo = Demo(tmp_path, torch.device("cpu"), {})
    small = Image.new("RGB", (12, 10), "white")
    sr, pair, status = demo.generate(small, "Bicubique", 4, 25)
    assert sr.size == pair[0].size == pair[1].size == (48, 40)
    assert "ms sur CPU" in status
    with pytest.raises(FileNotFoundError, match="Poids cnn ×2 absents"):
        demo.generate(small, "CNN résiduel", 2, 25)


def test_gradio_defines_comparison_and_generation_endpoint(tmp_path, monkeypatch):
    pytest.importorskip("gradio")
    monkeypatch.setenv("GRADIO_ANALYTICS_ENABLED", "False")
    monkeypatch.setenv("GRADIO_TEMP_DIR", str(tmp_path))
    demo = Demo(tmp_path, torch.device("cpu"), {})
    app = create_app(demo)
    assert any(c["type"] == "imageslider" for c in app.config["components"])
    assert any(d["api_name"] == "agrandir" for d in app.config["dependencies"])
    endpoint = next(d for d in app.config["dependencies"] if d["api_name"] == "comparer")
    types = {component["id"]: component["type"] for component in app.config["components"]}
    assert [types[i] for i in endpoint["outputs"]] == ["image"] * 4 + ["html"]
    controls = {c["props"].get("elem_id"): c for c in app.config["components"]}
    button = controls["apply-model"]
    assert button["props"]["value"] == "Appliquer"
    deps = app.config["dependencies"]
    apply = next(d for d in deps if d["api_name"] == "agrandir")
    assert (button["id"], "click") in map(tuple, apply["targets"])
    preview = next(d for d in deps if (controls["models"]["id"], "input") in map(tuple, d["targets"])
                   and d["outputs"] == apply["outputs"])
    assert [types[i] for i in preview["outputs"]] == ["image", "imageslider", "markdown"]
    auto = app.fns[preview["id"]].fn
    assert auto(None, "GAN", "4", 25, None) == (None, None, "")
    original = Image.new("RGB", (48, 40), "red")
    output, pair, text = auto(None, "Bicubique", "4", 25, original)
    assert output.size == pair[0].size == original.size
    assert "Bicubique ×4" in text and "12 × 10" in text


@pytest.mark.parametrize("label", LABELS)
@pytest.mark.parametrize("scale", [2, 4])
def test_apply_routes_selected_model_and_labels_actual_output(tmp_path, label, scale):
    demo = Demo(tmp_path, torch.device("cpu"), {})
    calls = []
    demo.get_model = lambda name, factor: calls.append((name, factor)) or Bicubic(factor)
    image = Image.new("RGB", (22, 16), "green")
    output, (before, after), status = demo.generate(image, label, scale, 25)
    assert calls == [(LABELS[label], scale)]
    assert before.size == output.size == (22 * scale, 16 * scale)
    assert after == output and before == image.resize(output.size, Image.Resampling.NEAREST)
    assert f"{label} ×{scale}" in status and "ms sur CPU" in status
    assert ("25 pas DDIM" in status) == (label == "Diffusion")


def test_apply_rejects_invalid_selection_and_large_input(tmp_path):
    demo = Demo(tmp_path, torch.device("cpu"), {})
    with pytest.raises(ValueError, match="Chargez"):
        demo.generate(None, "GAN", 2, 25)
    with pytest.raises(ValueError, match="méthode"):
        demo.generate(Image.new("RGB", (16, 16)), "Autre", 4, 25)
    for label, limit in (("Diffusion", 256), ("GAN", 512)):
        with pytest.raises(ValueError, match=str(limit)):
            demo.generate(Image.new("RGB", (limit + 1, 16)), label, 2, 25)
