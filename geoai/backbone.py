"""StreetCLIP: embeddings de imagen y clasificación zero-shot país -> región."""

import os

import numpy as np
import torch
from PIL import Image

from .countries import PRIOR_ALPHA, get_countries, prior
from .regions import REGIONS

MODEL_ID = os.environ.get("GEOAI_BACKBONE", "geolocal/StreetCLIP")

# Varias frases por clase: el promedio de sus embeddings es más estable que una sola.
TEMPLATES = [
    "A Street View photo in {}.",
    "A Google Street View image taken in {}.",
    "A photo of a road in {}.",
    "A street view of {}, showing the local landscape.",
]


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class StreetCLIP:
    def __init__(self, device: str | None = None):
        from transformers import CLIPModel, CLIPProcessor
        self.device = device or pick_device()
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model = CLIPModel.from_pretrained(MODEL_ID, torch_dtype=dtype).to(self.device).eval()
        self.proc = CLIPProcessor.from_pretrained(MODEL_ID)
        self.dtype = dtype
        self.countries = get_countries()
        self._country_txt = self._encode_classes([c.name for c in self.countries])
        pri = torch.tensor([prior(c.iso2) for c in self.countries], dtype=torch.float32)
        self._country_prior = (pri / pri.sum()).pow(PRIOR_ALPHA).to(self.device)
        self._region_txt: dict[str, torch.Tensor] = {}

    # ---------- embeddings ----------
    @staticmethod
    def _as_tensor(f):
        # según la versión de transformers puede venir un tensor o un objeto de salida
        if isinstance(f, torch.Tensor):
            return f
        for attr in ("image_embeds", "text_embeds", "pooler_output"):
            if getattr(f, attr, None) is not None:
                return getattr(f, attr)
        return f[0]

    @torch.no_grad()
    def _encode_text(self, prompts):
        t = self.proc(text=prompts, return_tensors="pt", padding=True).to(self.device)
        f = self._as_tensor(self.model.get_text_features(**t))
        return torch.nn.functional.normalize(f.float(), dim=-1)

    @torch.no_grad()
    def _encode_classes(self, names):
        embs = torch.stack([self._encode_text([t.format(n) for n in names]) for t in TEMPLATES])
        return torch.nn.functional.normalize(embs.mean(0), dim=-1)

    @torch.no_grad()
    def embed(self, images: list[Image.Image]) -> torch.Tensor:
        """Embeddings L2-normalizados [n, 768] (float32)."""
        px = self.proc(images=[im.convert("RGB") for im in images], return_tensors="pt")
        px = px["pixel_values"].to(self.device, self.dtype)
        f = self._as_tensor(self.model.get_image_features(pixel_values=px))
        return torch.nn.functional.normalize(f.float(), dim=-1)

    def embed_np(self, images) -> np.ndarray:
        return self.embed(images).cpu().numpy()

    # ---------- zero-shot ----------
    def _probs(self, img_emb, txt_emb):
        scale = self.model.logit_scale.exp().float()
        logits = scale * img_emb @ txt_emb.T            # [n_vistas, n_clases]
        return logits.softmax(-1).mean(0)               # promedio de las vistas

    def _country_p(self, img_emb):
        p = self._probs(img_emb, self._country_txt) * self._country_prior
        return p / p.sum()

    @torch.no_grad()
    def zero_shot_countries(self, img_emb, k: int = 5):
        p = self._country_p(img_emb)
        top = p.topk(min(k, len(p)))
        return [(self.countries[i].iso2, float(v)) for v, i in zip(top.values, top.indices)]

    @torch.no_grad()
    def country_probs(self, img_emb) -> dict[str, float]:
        p = self._country_p(img_emb).cpu().numpy()
        return {c.iso2: float(v) for c, v in zip(self.countries, p)}

    @torch.no_grad()
    def zero_shot_regions(self, img_emb, iso2: str, k: int = 3):
        regs = REGIONS.get(iso2)
        if not regs:
            return []
        if iso2 not in self._region_txt:
            cname = next(c.name for c in self.countries if c.iso2 == iso2)
            self._region_txt[iso2] = self._encode_classes([f"{r[0]}, {cname}" for r in regs])
        p = self._probs(img_emb, self._region_txt[iso2])
        top = p.topk(min(k, len(p)))
        return [(regs[i][0], regs[i][1], regs[i][2], float(v))
                for v, i in zip(top.values, top.indices)]
