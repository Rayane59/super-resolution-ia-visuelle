"""Download DIV2K HR and hold-out HR benchmarks into the ignored data directory."""
import argparse
import json
from pathlib import Path, PurePosixPath
import random
import shutil
from urllib.request import urlopen
from zipfile import ZipFile


DIV2K = "https://data.vision.ee.ethz.ch/cvl/DIV2K"
BENCHMARKS = {"Set5": 5, "Set14": 14}
SELFEX = "https://raw.githubusercontent.com/jbhuang0604/SelfExSR/8f6dd8c1d20cb7e8792a7177b4f6fd677633f598/data"


def download(url: str, target: Path) -> None:
    if target.is_file():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".part")
    print(f"Téléchargement {target.name}", flush=True)
    with urlopen(url, timeout=60) as source, partial.open("wb") as output:
        shutil.copyfileobj(source, output, length=1024 * 1024)
    partial.replace(target)


def split_names(seed: int, train_count: int) -> dict[str, list[str]]:
    if not 200 <= train_count <= 400:
        raise ValueError("Sélectionner entre 200 et 400 images DIV2K d’entraînement.")
    rng = random.Random(seed)
    return {
        "train": [f"{i:04}.png" for i in sorted(rng.sample(range(1, 801), train_count))],
        "val": [f"{i:04}.png" for i in sorted(rng.sample(range(801, 901), 50))],
    }


def extract_selected(archive: Path, folder: Path, names: list[str]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    wanted = set(names)
    with ZipFile(archive) as source:
        members = {PurePosixPath(entry.filename).name: entry for entry in source.infolist()
                   if not entry.is_dir() and PurePosixPath(entry.filename).name in wanted}
        if missing := wanted.difference(members):
            raise ValueError(f"{archive.name} : fichiers absents {sorted(missing)}")
        for name in names:
            target = folder / name
            if target.is_file():
                continue
            partial = target.with_suffix(".png.part")
            with source.open(members[name]) as member, partial.open("wb") as output:
                shutil.copyfileobj(member, output)
            partial.replace(target)


def prepare_div2k(root: Path, seed: int, train_count: int, keep_archives: bool) -> None:
    partitions = split_names(seed, train_count)
    for split, official in (("train", "train"), ("val", "valid")):
        name = f"DIV2K_{official}_HR.zip"
        folder = root / "DIV2K" / split
        if all((folder / image).is_file() for image in partitions[split]):
            continue
        archive = root / "archives" / name
        download(f"{DIV2K}/{name}", archive)
        extract_selected(archive, folder, partitions[split])
        if not keep_archives:
            archive.unlink()
    manifest = root / "div2k_split.json"
    partial = manifest.with_suffix(".json.part")
    partial.write_text(json.dumps({"seed": seed, "source": DIV2K, **partitions}, indent=2) + "\n",
                       encoding="utf-8")
    partial.replace(manifest)


def prepare_benchmarks(root: Path) -> None:
    for name, count in BENCHMARKS.items():
        for index in range(1, count + 1):
            image = f"img_{index:03}_SRF_2_HR.png"
            download(f"{SELFEX}/{name}/image_SRF_2/{image}", root / name / image)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/raw"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-count", type=int, default=200)
    parser.add_argument("--only", choices=("div2k", "benchmarks"))
    parser.add_argument("--keep-archives", action="store_true")
    args = parser.parse_args()
    if args.only != "div2k":
        prepare_benchmarks(args.root)
    if args.only != "benchmarks":
        prepare_div2k(args.root, args.seed, args.train_count, args.keep_archives)


if __name__ == "__main__":
    main()
