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
from demo.comparison import LABELS, SAMPLE, compare, prepare_pair, sample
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
        ddim = f" · {steps} pas DDIM" if method == "diffusion" else ""
        elapsed = f"{latency:.3f}".replace(".", ",")
        status = (f"**{label} ×{scale}** · {image.width} × {image.height} → "
                  f"{result.width} × {result.height} px{ddim} · "
                  f"Inférence en {elapsed} ms sur {self.device.type.upper()}")
        return result, (before, result), status


def create_app(demo: Demo):
    import gradio as gr

    def run(image, method, scale, steps, reference=None):
        try:
            if image is None and reference is not None:
                image, _, _ = prepare_pair(None, reference, int(scale))
            return demo.generate(image, method, int(scale), int(steps))
        except (OSError, ValueError, RuntimeError) as error:
            raise gr.Error(str(error), print_exception=False) from error

    def preview(image, method, scale, steps, reference):
        # Selecting a method first is valid, even before uploading an image.
        if image is None and reference is None:
            return None, None, ""
        return run(image, method, scale, steps, reference)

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

    with gr.Blocks(title="Super-résolution à faible coût") as app:
        device = "GPU · CUDA" if demo.device.type == "cuda" else "CPU"
        gr.HTML('<header id="sr-header"><div><small>EMSI &nbsp; / &nbsp; DATA ET INTELLIGENCE ARTIFICIELLE</small>'
                '<h1>Super-résolution à faible coût</h1></div>'
                f'<span class="device">{device}</span></header>')
        with gr.Row(elem_id="controls", equal_height=True):
            with gr.Column(scale=5, min_width=320, elem_id="source-panel"):
                gr.HTML('<h2 class="panel-title">Images sources</h2>')
                with gr.Row(elem_id="sources"):
                    image = gr.Image(type="pil", sources=["upload"], label="Basse résolution",
                                     format="png", height=180, min_width=138)
                    reference = gr.Image(type="pil", sources=["upload"], label="Original HD (optionnel)",
                                         format="png", height=180, min_width=138)
                with gr.Row(elem_id="source-actions"):
                    example = gr.Button("Charger le papillon", size="sm", visible=SAMPLE.is_file(),
                                        min_width=130, scale=3)
                    reset = gr.Button("Effacer les images", size="sm", min_width=125, scale=2)
            with gr.Column(scale=5, min_width=355, elem_id="settings"):
                gr.HTML('<h2 class="panel-title">Modèle et réglages</h2>')
                method = gr.Radio(list(LABELS), value="Bicubique", label="Modèle",
                                  elem_id="models", show_label=False)
                with gr.Row(elem_id="params"):
                    scale = gr.Radio([("×2", "2"), ("×4", "4")], value="4", label="Agrandissement",
                                     min_width=115, scale=2, elem_id="factor")
                    steps = gr.Slider(10, 50, 25, step=1, label="Pas DDIM",
                                      min_width=165, scale=3, elem_id="ddim")
                with gr.Row(elem_id="actions"):
                    submit = gr.Button("Appliquer", variant="primary", elem_id="apply-model",
                                       min_width=115, scale=2)
                    all_button = gr.Button("Comparer les 4 méthodes", elem_id="compare",
                                           min_width=178, scale=3)
        help_text = gr.Markdown(
            "Chargez une image puis cliquez sur **Appliquer**. "
            "Changer de modèle actualise aussi l’aperçu.", elem_id="sr-help")
        with gr.Column(elem_id="single-results"):
            time = gr.Markdown(elem_id="single-time")
            with gr.Row(elem_id="preview-pair"):
                result = gr.Image(label="Image reconstruite", interactive=False, format="png",
                                  height=320, buttons=["download", "fullscreen"])
                comparison = gr.ImageSlider(label="Avant / après", interactive=False, format="png",
                                            height=320, buttons=["fullscreen"])
            gr.Markdown("Déplacez le curseur pour voir l’entrée agrandie à gauche et la "
                        "reconstruction à droite.", elem_id="slider-help")
        with gr.Column(elem_id="all-results"):
            gr.HTML('<h2 class="panel-title">Comparaison des quatre méthodes</h2>')
            with gr.Row(elem_id="variants"):
                outputs = [gr.Image(label=label, interactive=False, format="png", height=226,
                                    min_width=140, buttons=["download", "fullscreen"]) for label in LABELS]
            scores = gr.HTML()
        with gr.Accordion("Comment obtenir les scores et choisir les images ?", open=False):
            gr.Markdown(
                "Pour mesurer le **PSNR, le SSIM et le LPIPS**, ajoutez l’original HD de la même scène "
                "avec le même cadrage. À ×4, une entrée de 64 × 64 px exige un original de 256 × 256 px. "
                "Vous pouvez aussi déposer uniquement l’original HD. Le programme crée alors l’entrée "
                "par réduction bicubique.\n\n"
                "Sans original, la comparaison affiche le temps et l’écart entre l’entrée et la sortie "
                "réduite. La limite d’entrée est de **256 px** de côté pour la comparaison et la "
                "diffusion, et de **512 px** pour les autres traitements individuels. "
                "Le fichier ne doit pas dépasser 12 Mo. Les pas DDIM ne concernent que la diffusion.")
        gr.Markdown("Les détails générés sont des estimations. Conservez l’image originale.",
                    elem_id="sr-note")

        private = dict(api_visibility="private", show_progress="hidden")
        shared = dict(concurrency_id="inference", concurrency_limit=1)
        example.click(load_example, scale, [image, reference], **private, **shared)
        reset.click(lambda: (None, None), outputs=[image, reference], **private, **shared)
        scale.input(adjust_example, [image, reference, scale], image, **private)
        # Keep invalidation in the same queue as inference so an older request cannot
        # restore stale results after the user changes the input.
        gr.on([image.upload, image.clear, reference.upload, reference.clear, scale.input,
               steps.change, example.click, reset.click, all_button.click, submit.click, method.input],
              lambda: ("", ""), outputs=[time, scores], **private, **shared)
        inputs = [image, method, scale, steps, reference]
        individual = [result, comparison, time]
        auto = method.input(preview, inputs, individual, api_visibility="private",
                            trigger_mode="always_last", show_progress_on=help_text, **shared)
        apply = submit.click(run, inputs, individual, api_name="agrandir",
                             show_progress_on=help_text, **shared)
        compare_all = all_button.click(run_all, inputs=[image, reference, scale, steps],
                                       outputs=[*outputs, scores], api_name="comparer",
                                       show_progress_on=help_text, **shared)
        # Bring the result into view on a projector or a narrow browser pane.
        for action in (auto, apply, compare_all):
            action.success(fn=None, js="""() => {
                requestAnimationFrame(() => {
                    const panel = document.querySelector(
                        '#single-results:has(#single-time p), #all-results:has(.scores)'
                    );
                    if (panel) panel.scrollIntoView({block: 'nearest', behavior: 'smooth'});
                });
            }""", **private)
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
    import gradio as gr
    theme = gr.themes.Default(primary_hue="teal", neutral_hue="slate",
                              font=["Segoe UI", "Arial", "sans-serif"])
    app.launch(share=args.share, server_name="127.0.0.1", server_port=args.port, max_file_size="12mb",
               theme=theme, footer_links=[], css=Path(__file__).with_name("style.css").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
