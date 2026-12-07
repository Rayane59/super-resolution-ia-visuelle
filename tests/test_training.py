import json

from PIL import Image
import torch

from src.inference import load_model
from src.train import Config, train


def tiny_data(root):
    manifest = {}
    for split in ("train", "val"):
        path = root / "DIV2K" / split
        path.mkdir(parents=True)
        names = ["one.png", "two.png"]
        for i, name in enumerate(names):
            Image.new("RGB", (48, 48), (70 + i, 110, 130)).save(path / name)
        manifest[split] = names
    (root / "div2k_split.json").write_text(json.dumps(manifest), encoding="utf-8")


def test_cnn_training_checkpoint_and_resume(tmp_path):
    torch.set_num_threads(1)
    root, out = tmp_path / "data", tmp_path / "out"
    tiny_data(root)
    config = Config("cnn", 2, 32, 0.001, 1, 1, 42, 8, 1, workers=0, accum=3)
    device = torch.device("cpu")
    assert len(train(config, root, out, device)) == 1
    config.epochs = 2
    assert len(train(config, root, out, device, resume=True)) == 2
    model = load_model("cnn", 2, device, out / "best.pt")
    assert model(torch.zeros(1, 3, 16, 20)).shape == (1, 3, 32, 40)
