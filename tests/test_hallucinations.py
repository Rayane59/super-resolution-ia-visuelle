import torch

from src.datasets import tensor_image
from src.hallucinations import catalogue, error_maps


def test_structure_and_catalogue_artifacts(tmp_path):
    torch.set_num_threads(1)
    hr = torch.full((3, 48, 48), 0.5)
    sr = hr.clone()
    sr[:, 10:30:2, :] = 0.95
    assert all(not m.any() for m in error_maps(hr, hr))
    assert error_maps(sr, hr)[2].max().item() > 0
    folder = tmp_path / "results/images/Set5/x2/one"
    folder.mkdir(parents=True)
    tensor_image(hr).save(folder / "hr.png")
    tensor_image(sr).save(folder / "gan.png")
    out = tmp_path / "catalogue"
    rows = catalogue(tmp_path / "results", out, 24, 2, None)
    assert rows and rows[0]["category_suggested"] == "texture ou bord ajouté"
    assert (out / rows[0]["figure"]).is_file()
    assert (out / "Set5/x2/one/gan/ecart_gradient.png").is_file()
    assert (out / "catalogue.csv").is_file()
