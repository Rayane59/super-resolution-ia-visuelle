import torch

from src.inference import load_model
from src.models.diffusion import DiffusionSR
from src.train import Config, train
from test_training import tiny_data


def test_ddim_shape_seed_and_step_count():
    torch.set_num_threads(1)
    model = DiffusionSR(2, 8, 1, timesteps=20).eval()
    lr = torch.rand(1, 3, 7, 9)
    a, b = model(lr, 3, 4), model(lr, 3, 4)
    assert a.shape == (1, 3, 14, 18)
    assert torch.equal(a, b)
    assert not torch.equal(a, model(lr, 6, 4))
    assert not torch.equal(a, model(lr, 3, 9))
    assert torch.isfinite(a).all() and a.min() >= 0 and a.max() <= 1


def test_diffusion_training_and_checkpoint(tmp_path):
    torch.set_num_threads(1)
    root, out = tmp_path / "data", tmp_path / "out"
    tiny_data(root)
    config = Config("diffusion", 4, 32, 0.001, 1, 1, 42, 8, 1, workers=0, timesteps=32)
    device = torch.device("cpu")
    history = train(config, root, out, device)
    assert history[0]["val_noise_mse"] > 0
    model = load_model("diffusion", 4, device, out / "best.pt")
    assert model(torch.zeros(1, 3, 8, 10), steps=4).shape == (1, 3, 32, 40)
