"""Local or Colab interactive super-resolution."""
import argparse
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

import torch
from PIL import Image, ImageOps

from data.download_data import download
from src.datasets import image_tensor, tensor_image
from src.inference import load_model, measure, predictor
from src.utils import device_for


LABELS = {"Bicubique": "bicubic", "CNN résiduel": "cnn", "GAN": "gan", "Diffusion": "diffusion"}


class Demo:
    def __init__(self, checkpoints: Path, device: torch.device, sources: dict):
        self.checkpoints = checkpoints
        self.device = device
        self.sources = sources
        self.get_model = lru_cache(maxsize=1)(self._load)

    def _load(self, method: str, scale: int) -> torch.nn.Module:
        name = f"{method}_x{scale}"
        target = self.checkpoints / name / "best.pt"
        if method == "bicubic" or target.is_file():
            return load_model(method, scale, self.device, target)
        entry = self.sources.get(name)
        if not entry:
            raise FileNotFoundError(
                f"Poids {method} ×{scale} absents. Lancez l’entraînement ou configurez "
                f"une URL HTTPS pour {name} avec --weight-urls. Le bicubique est disponible.")
        url = entry["url"]
        if urlsplit(url).scheme != "https":
            raise ValueError("Le lien configuré pour les poids doit utiliser HTTPS.")
        target.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=target.parent) as directory:
            downloaded = Path(directory) / "downloaded.pt"
            download(url, downloaded)
            if expected := entry.get("sha256"):
                with downloaded.open("rb") as source:
                    digest = hashlib.file_digest(source, "sha256").hexdigest()
                if digest.lower() != expected.lower():
                    raise ValueError("L’empreinte SHA-256 des poids téléchargés ne correspond pas.")
            model = load_model(method, scale, self.device, downloaded)
            downloaded.replace(target)
        return model

    def generate(self, image: Image.Image | None, label: str, scale: int, steps: int):
        if image is None:
            raise ValueError("Chargez d’abord une image basse résolution.")
        if label not in LABELS or scale not in (2, 4):
            raise ValueError("Choisissez une méthode et un facteur valide.")
        method = LABELS[label]
        image = ImageOps.exif_transpose(image).convert("RGB")
        limit = 256 if method == "diffusion" else 512
        if max(image.size) > limit:
            raise ValueError(f"Pour {label}, utilisez une image de {limit} px de côté maximum.")
        model = self.get_model(method, scale)
        lr = image_tensor(image).unsqueeze(0).to(self.device)
        result, latency, _ = measure(predictor(model, steps, 42), lr, warmup=0, repeats=1)
        result = tensor_image(result[0])
        before = image.resize(result.size, Image.Resampling.NEAREST)
        return result, (before, result), f"{latency:.1f} ms sur {self.device.type.upper()}"


def create_app(demo: Demo):
    import gradio as gr

    def run(image, method, scale, steps):
        try:
            return demo.generate(image, method, int(scale), int(steps))
        except (OSError, ValueError, RuntimeError) as error:
            raise gr.Error(str(error), print_exception=False) from error

    with gr.Blocks(title="Super-résolution à faible coût") as app:
        gr.Markdown("# Super-résolution à faible coût\nChargez une petite image et comparez les détails.")
        with gr.Row():
            image = gr.Image(type="pil", sources=["upload"], label="Image basse résolution")
            result = gr.Image(label="Résultat SR", interactive=False, format="png")
        with gr.Row():
            method = gr.Dropdown(list(LABELS), value="Bicubique", label="Méthode")
            scale = gr.Radio([("×2", "2"), ("×4", "4")], value="2", label="Facteur")
            steps = gr.Slider(10, 50, 25, step=1, label="Pas DDIM (diffusion)")
        submit = gr.Button("Agrandir", variant="primary")
        time = gr.Textbox(label="Temps d’inférence", interactive=False)
        comparison = gr.ImageSlider(label="LR agrandie à gauche, SR à droite",
                                    interactive=False, format="png")
        gr.Markdown("Les détails générés sont des estimations. Conservez l’image originale.")
        submit.click(run, inputs=[image, method, scale, steps],
                     outputs=[result, comparison, time], api_name="agrandir")
    return app.queue(default_concurrency_limit=1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    parser.add_argument("--weight-urls", type=Path, help="JSON contenant les liens HTTPS et SHA-256.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--share", action="store_true", help="Générer un lien public (Colab).")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
    if os.name == "nt":
        # Éviter le plantage natif de PyArrow pendant le suivi des requêtes Gradio.
        import pandas as pd
        pd.options.mode.string_storage = "python"
    torch.set_num_threads(min(4, torch.get_num_threads()))
    sources = json.loads(args.weight_urls.read_text(encoding="utf-8")) if args.weight_urls else {}
    app = create_app(Demo(args.checkpoints, device_for(args.device), sources))
    app.launch(share=args.share, server_name="127.0.0.1", server_port=args.port, max_file_size="12mb")


if __name__ == "__main__":
    main()
