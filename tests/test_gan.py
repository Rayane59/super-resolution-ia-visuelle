import torch
from torch import nn

from src.train import Config, train
from test_training import tiny_data


def test_gan_warmup_then_adversarial_update(tmp_path, monkeypatch):
    class Features(nn.Module):
        def forward(self, fake, real):
            return (fake - real).abs().mean()

    monkeypatch.setattr("src.train.AlexFeatures", Features)
    torch.set_num_threads(1)
    root, out = tmp_path / "data", tmp_path / "out"
    tiny_data(root)
    config = Config("gan", 4, 32, 0.001, 2, 1, 42, 8, 1, workers=0, warmup_epochs=1)
    history = train(config, root, out, torch.device("cpu"))
    assert history[0]["train_d_loss"] is None
    assert history[1]["train_d_loss"] > 0
    before = torch.load(out / "warmup.pt", weights_only=True)["discriminator"]
    after = torch.load(out / "last.pt", weights_only=True)["discriminator"]
    assert not torch.equal(before["layers.0.weight"], after["layers.0.weight"])
