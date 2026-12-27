"""Side-by-side evaluation with an optional, aligned high-resolution reference."""
from dataclasses import dataclass
from functools import lru_cache
from html import escape
from math import isinf, isnan
from pathlib import Path

from PIL import Image, ImageOps
import torch
from torch.nn import functional as F

from src.datasets import image_tensor, tensor_image
from src.inference import measure, predictor
from src.metrics import PerceptualDistance, fidelity

LABELS = {"Bicubique": "bicubic", "CNN résiduel": "cnn", "GAN": "gan", "Diffusion": "diffusion"}
ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data/raw/Set5/img_003_SRF_2_HR.png"


def reduced(image, scale):
    return image.resize((image.width // scale, image.height // scale), Image.Resampling.BICUBIC)


def sample(scale=4):
    if not SAMPLE.is_file():
        raise ValueError("Exemple absent. Téléchargez Set5 ou importez votre image.")
    with Image.open(SAMPLE) as source:
        hr = source.convert("RGB")
    return reduced(hr, scale), hr


def prepare_pair(image, reference, scale):
    if scale not in (2, 4):
        raise ValueError("Choisissez le facteur ×2 ou ×4.")
    if reference is not None:
        reference = ImageOps.exif_transpose(reference).convert("RGB")
    origin = "original fourni"
    if image is None:
        if reference is None:
            raise ValueError("Ajoutez une image ou chargez le papillon pour commencer.")
        if max(reference.size) > 256 * scale:
            raise ValueError(f"À ×{scale}, limitez l’original à {256 * scale} px de côté "
                             "pour obtenir une entrée de 256 px maximum.")
        if any(n % scale for n in reference.size) or min(reference.size) < scale:
            raise ValueError(f"Les dimensions de l’original doivent être divisibles par {scale}.")
        image = reduced(reference, scale)
        origin = "entrée créée par réduction bicubique de l’original"
    else:
        image = ImageOps.exif_transpose(image).convert("RGB")
    if max(image.size) > 256:
        raise ValueError("La comparaison inclut la diffusion. Limitez l’entrée à 256 px de côté "
                         "ou déposez uniquement l’original dans la zone de référence.")
    if min(image.size) < 3:
        raise ValueError("L’entrée doit mesurer au moins 3 pixels de chaque côté.")
    if reference is None and SAMPLE.is_file():
        # Only recognize an exact pixel match, never the filename alone.
        lr, hr = sample(scale)
        if image.size == lr.size and image.tobytes() == lr.tobytes():
            reference, origin = hr, "original du papillon reconnu dans Set5"
    expected = (image.width * scale, image.height * scale)
    if reference is not None and reference.size != expected:
        raise ValueError(f"À ×{scale}, l’original doit mesurer {expected[0]} × {expected[1]} px. "
                         "Retirez-le pour comparer sans référence ou rechargez le papillon.")
    return image, reference, origin


@lru_cache(maxsize=1)
def perceptual_model():
    # Use the local training cache. Never start a large download from an interactive request.
    hub = Path(torch.hub.get_dir())
    local = ROOT / "checkpoints/torch/hub"
    name = "checkpoints/alexnet-owt-7be5be79.pth"
    if not (hub / name).is_file():
        if not (local / name).is_file():
            raise FileNotFoundError("Poids AlexNet absents du cache local.")
        torch.hub.set_dir(str(local))
    return PerceptualDistance()


@dataclass
class Result:
    label: str
    image: Image.Image | None = None
    ms: float | None = None
    psnr: float | None = None
    ssim: float | None = None
    lpips: float | None = None
    lr_error: float | None = None


@dataclass
class Comparison:
    rows: list[Result]
    details: str
    warnings: list[str]
    has_reference: bool

    def table(self):
        columns = [("ms", "Temps (ms) ↓", 3, min)]
        if self.has_reference:
            columns += [("psnr", "PSNR Y (dB) ↑", 2, max), ("ssim", "SSIM Y ↑", 4, max),
                        ("lpips", "LPIPS ↓", 4, min)]
        else:
            columns.append(("lr_error", "Écart LR (0–255) ↓", 2, min))
        cells = [[f'<th scope="row">{escape(row.label)}</th>'] for row in self.rows]
        for key, _, precision, best in columns:
            values = [getattr(row, key) for row in self.rows]
            valid = [v for v in values if v is not None and not isnan(v)]
            target = best(valid) if len(valid) > 1 else None
            for line, value in zip(cells, values):
                if value is None or isnan(value):
                    line.append("<td>—</td>")
                    continue
                text = "∞" if isinf(value) else f"{value:.{precision}f}".replace(".", ",")
                if value == target:
                    text = f'<strong title="Meilleure valeur">{text}</strong>'
                line.append(f"<td>{text}</td>")
        headers = "".join(f'<th scope="col">{title}</th>' for _, title, _, _ in columns)
        body = "".join("<tr>" + "".join(line) + "</tr>" for line in cells)
        notes = ("PSNR et SSIM évaluent la fidélité en luminance. LPIPS mesure la distance perceptuelle."
                 if self.has_reference else
                 "Sans original, PSNR, SSIM et LPIPS sont indisponibles. L’écart LR mesure la différence "
                 "moyenne de couleur entre l’entrée et la sortie réduite à sa taille. "
                 "Il ne garantit pas la fidélité des détails.")
        warnings = "".join(f'<p class="notice">{escape(w)}</p>' for w in self.warnings)
        return (
            '<div class="scores"><div class="score-scroll">'
            '<table aria-label="Mesures par méthode"><thead><tr><th scope="col">Méthode</th>'
            f'{headers}</tr></thead><tbody>{body}</tbody></table></div>'
            f'<p>{escape(self.details)}</p><p>{notes} Les flèches indiquent le sens favorable. '
            'Les meilleures valeurs sont en gras.</p>'
            f'{warnings}</div>'
        )


@torch.inference_mode()
def compare(demo, image, reference, scale, steps, progress=None):
    if not 10 <= steps <= 50:
        raise ValueError("Choisissez entre 10 et 50 pas DDIM.")
    image, reference, origin = prepare_pair(image, reference, scale)
    lr = image_tensor(image).unsqueeze(0)
    source = lr.to(demo.device)
    hr = image_tensor(reference).unsqueeze(0) if reference is not None else None
    warnings, rows = [], []
    distance = None
    if hr is not None:
        try:
            distance = perceptual_model()
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            warnings.append(f"LPIPS indisponible. {exc}")
    repeats = 3 if demo.device.type == "cuda" else 1
    for index, (label, method) in enumerate(LABELS.items()):
        if progress is not None:
            progress((index, len(LABELS)), desc=f"Reconstruction · {label}")
        row = Result(label)
        rows.append(row)
        try:
            model = demo.get_model(method, scale)
            output, row.ms, _ = measure(predictor(model, steps, 42), source,
                                        warmup=2 if repeats == 3 else 1, repeats=repeats)
            sr = output.float().cpu()
            row.image = tensor_image(sr[0])
        except (OSError, RuntimeError, ValueError, KeyError, EOFError) as exc:
            warnings.append(f"{label} indisponible. {exc}")
            continue
        if hr is None:
            back = image_tensor(reduced(row.image, scale)).unsqueeze(0)
            row.lr_error = F.l1_loss(back, lr).item() * 255
        else:
            psnr, ssim = fidelity(sr, hr, scale)
            row.psnr, row.ssim = psnr.item(), ssim.item()
            if distance is not None:
                try:
                    row.lpips = distance(sr, hr).item()
                except (ValueError, RuntimeError, OSError) as exc:
                    warnings.append(f"LPIPS indisponible pour {label}. {exc}")
    if not any(row.image is not None for row in rows):
        raise ValueError("Aucun résultat disponible. " + " ".join(warnings))
    timing = "moyenne de 3 passages" if repeats == 3 else "1 passage"
    details = (f"{image.width} × {image.height} → {image.width * scale} × {image.height * scale} px"
               f" · ×{scale} · {steps} pas DDIM · {demo.device.type.upper()} · {timing} après échauffement"
               " · hors chargement et calcul des scores")
    if hr is not None:
        details += f" · {origin}"
    return Comparison(rows, details, warnings, hr is not None)
