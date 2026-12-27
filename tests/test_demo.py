import pytest
from PIL import Image
import torch

from demo.app import Demo, create_app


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
    app = create_app(Demo(tmp_path, torch.device("cpu"), {}))
    assert any(c["type"] == "imageslider" for c in app.config["components"])
    assert any(d["api_name"] == "agrandir" for d in app.config["dependencies"])
    endpoint = next(d for d in app.config["dependencies"] if d["api_name"] == "comparer")
    types = {component["id"]: component["type"] for component in app.config["components"]}
    assert [types[i] for i in endpoint["outputs"]] == ["image"] * 4 + ["html"]
