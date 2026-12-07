from zipfile import ZipFile

from PIL import Image
import torch

from data.download_data import extract_selected, split_names
from src.datasets import SRDataset, image_tensor


def test_split_is_reproducible_and_respects_official_partitions():
    result = split_names(42, 200)
    assert result == split_names(42, 200) and result != split_names(43, 200)
    assert len(set(result["train"])) == 200 and len(set(result["val"])) == 50
    assert max(result["train"]) <= "0800.png" < min(result["val"])


def test_extracts_only_requested_member(tmp_path):
    archive = tmp_path / "source.zip"
    with ZipFile(archive, "w") as output:
        output.writestr("inside/0001.png", b"selected")
        output.writestr("inside/0002.png", b"other")
    out = tmp_path / "out"
    extract_selected(archive, out, ["0001.png"])
    assert [(p.name, p.read_bytes()) for p in out.iterdir()] == [("0001.png", b"selected")]


def test_pairs_use_identical_bicubic_degradation_and_modcrop(tmp_path):
    path = tmp_path / "photo.png"
    image = Image.new("RGB", (137, 143), (100, 160, 255))
    image.save(path)
    for scale in (2, 4):
        patches = SRDataset([path], scale, 128, training=True, repeats=2)
        lr, hr, name = patches[1]
        assert len(patches) == 2 and name == "photo"
        assert lr.shape == (3, 128 // scale, 128 // scale) and hr.shape == (3, 128, 128)
        assert torch.equal(lr, image_tensor(image.resize(lr.shape[1:], Image.Resampling.BICUBIC)))
    lr, hr, _ = SRDataset([path], 4)[0]
    assert hr.shape == (3, 140, 136) and lr.shape == (3, 35, 34)
