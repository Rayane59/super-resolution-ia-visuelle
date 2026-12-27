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
from demo.comparison import LABELS, SAMPLE, compare, sample
from src.datasets import image_tensor, tensor_image
from src.inference import load_model, measure, predictor
from src.utils import device_for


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

    def run_all(image, reference, scale, steps, progress=gr.Progress()):
        try:
            progress(0, desc="Préparation de la comparaison")
            report = compare(demo, image, reference, int(scale), int(steps), progress)
            progress(1, desc="Préparation des résultats")
            return *(row.image for row in report.rows), report.table()
        except (OSError, ValueError, RuntimeError) as error:
            raise gr.Error(str(error), print_exception=False) from error

    def load_example(scale):
        try:
            return sample(int(scale))
        except (OSError, ValueError) as error:
            raise gr.Error(str(error), print_exception=False) from error

    def adjust_example(image, reference, scale):
        if image is not None and reference is not None and SAMPLE.is_file():
            old, hr = sample(4 if scale == "2" else 2)
            if image == old and reference == hr:
                return sample(int(scale))[0]
        return gr.skip()

    def show(view=""):
        return gr.update(visible=view == "single"), gr.update(visible=view == "all")

    with gr.Blocks(title="Super-résolution à faible coût") as app:
        gr.HTML('<header id="sr-header"><div><h1>Super-résolution à faible coût</h1>'
                '<p>Agrandissez une image et comparez les détails reconstruits par quatre méthodes.</p>'
                f'</div><span>{demo.device.type.upper()}</span></header>')
        with gr.Row(elem_id="controls"):
            with gr.Column(scale=5, min_width=310):
                with gr.Row(elem_id="sources"):
                    image = gr.Image(type="pil", sources=["upload"], label="Image basse résolution",
                                     format="png", height=196, min_width=145)
                    reference = gr.Image(type="pil", sources=["upload"], label="Original HD (facultatif)",
                                         format="png", height=196, min_width=145)
                with gr.Row():
                    example = gr.Button("Charger le papillon", size="sm", visible=SAMPLE.is_file())
                    reset = gr.Button("Effacer les images", size="sm")
            with gr.Column(scale=4, min_width=305, elem_id="settings"):
                with gr.Row():
                    scale = gr.Radio([("×2", "2"), ("×4", "4")], value="4", label="Facteur",
                                     min_width=120, scale=2)
                    steps = gr.Slider(10, 50, 25, step=1, label="Pas DDIM (diffusion)",
                                      min_width=170, scale=3)
                all_button = gr.Button("Comparer les 4 méthodes", variant="primary", elem_id="compare")
                with gr.Row(equal_height=True):
                    method = gr.Dropdown(list(LABELS), value="Bicubique", label="Méthode unique",
                                         min_width=160, scale=3)
                    submit = gr.Button("Agrandir", min_width=100, scale=2)
        help_text = gr.Markdown(
            "**Pour comparer**, utilisez une entrée de 256 px de côté maximum. "
            "Ajoutez son original HD aligné pour obtenir les scores, ou déposez uniquement "
            "l’original pour créer l’entrée automatiquement.", elem_id="sr-help")
        with gr.Column(visible=False, elem_id="all-results") as multi:
            with gr.Row(elem_id="variants"):
                outputs = [gr.Image(label=label, interactive=False, format="png", height=236,
                                    min_width=140, buttons=["download", "fullscreen"]) for label in LABELS]
            scores = gr.HTML()
        with gr.Column(visible=False) as single:
            with gr.Row():
                result = gr.Image(label="Résultat SR", interactive=False, format="png", height=320)
                comparison = gr.ImageSlider(label="Entrée agrandie à gauche, résultat à droite",
                                            interactive=False, format="png", height=320)
            time = gr.Textbox(label="Temps d’inférence", interactive=False)
        gr.Markdown("Les détails générés sont des estimations. Conservez l’image originale.",
                    elem_id="sr-note")

        private = dict(api_visibility="private", show_progress="hidden")
        shared = dict(concurrency_id="inference", concurrency_limit=1)
        views = [single, multi]
        example.click(load_example, scale, [image, reference], **private)
        reset.click(lambda: (None, None), outputs=[image, reference], **private)
        scale.input(adjust_example, [image, reference, scale], image, **private)
        gr.on([image.change, reference.change, scale.change, steps.change],
              lambda: show(), outputs=views, **private, **shared)
        method.change(lambda: gr.update(visible=False), outputs=single, **private)
        submit.click(run, inputs=[image, method, scale, steps],
                     outputs=[result, comparison, time], api_name="agrandir",
                     show_progress_on=help_text, **shared).success(
                         lambda: show("single"), outputs=views, **private)
        all_button.click(run_all, inputs=[image, reference, scale, steps],
                         outputs=[*outputs, scores], api_name="comparer",
                         show_progress_on=help_text, **shared).success(
                             lambda: show("all"), outputs=views, scroll_to_output=True, **private)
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
        # Charger pandas avant de configurer les threads PyTorch sous Windows.
        import pandas as pd
        pd.options.mode.string_storage = "python"
    torch.set_num_threads(min(4, torch.get_num_threads()))
    sources = json.loads(args.weight_urls.read_text(encoding="utf-8")) if args.weight_urls else {}
    app = create_app(Demo(args.checkpoints, device_for(args.device), sources))
    app.launch(share=args.share, server_name="127.0.0.1", server_port=args.port, max_file_size="12mb",
               css=Path(__file__).with_name("style.css").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
