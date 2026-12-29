"""Konkurencyjna weryfikacja etykiet zdjęć modelem CLIP (zero-shot po wszystkich klasach naraz).

Zamiast pytać "czy to zdjęcie pasuje do opisu swojej klasy" (co nie wykrywa pomyłek między podobnymi
modelami), liczymy rozkład prawdopodobieństwa po WSZYSTKICH 66 klasach i sprawdzamy, czy etykieta
zdjęcia jest wysoko w rankingu. Dodatkowo klasyfikujemy rodzaj ujęcia (zewnętrzne vs wnętrze/detal).
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
CLASSES_JSON = ROOT / "services" / "ai-engine" / "src" / "classes.json"

DEFAULT_MODEL = "ViT-L-14"
DEFAULT_PRETRAINED = "laion2b_s32b_b82k"
CLASS_TEMPLATES = (
    "a photo of a {make} {model}.",
    "a photo of a {make} {model} car.",
    "a {make} {model}, a type of car.",
)
EXTERIOR_PROMPTS = ("a photo of a car.", "a photo of the exterior of a car.")
NON_EXTERIOR_PROMPTS = {
    "interior": "a photo of the interior of a car, dashboard and seats.",
    "wheel": "a close-up photo of a car wheel.",
    "detail": "a close-up photo of a car headlight, grille or badge.",
    "engine": "a photo of a car engine.",
    "drawing": "an illustration or drawing of a car.",
    "toy": "a toy model car.",
    "no_car": "a photo that does not contain a car.",
    "text": "an advertisement or screenshot with text.",
}


def load_classes() -> list[tuple[str, str]]:
    data = json.loads(CLASSES_JSON.read_text(encoding="utf-8"))["classes"]
    return [(c["make"], c["model"]) for c in data]


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


class ClipVerifier:
    def __init__(
        self,
        device: str = "cuda",
        model_name: str = DEFAULT_MODEL,
        pretrained: str = DEFAULT_PRETRAINED,
    ) -> None:
        import open_clip
        import torch

        self.torch = torch
        self.device = device
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained
        )
        self.model = self.model.to(device).eval()
        self.tokenizer = open_clip.get_tokenizer(model_name)
        self.classes = load_classes()
        self.class_text = self._encode_prompts(
            [[t.format(make=m, model=c) for t in CLASS_TEMPLATES] for m, c in self.classes]
        )
        view_groups = [list(EXTERIOR_PROMPTS)] + [[p] for p in NON_EXTERIOR_PROMPTS.values()]
        self.view_names = ["exterior", *NON_EXTERIOR_PROMPTS.keys()]
        self.view_text = self._encode_prompts(view_groups)

    def _encode_prompts(self, groups: Sequence[Sequence[str]]) -> np.ndarray:
        out = []
        with self.torch.no_grad():
            for prompts in groups:
                t = self.tokenizer(list(prompts)).to(self.device)
                f = self.model.encode_text(t)
                f = f / f.norm(dim=-1, keepdim=True)
                f = f.mean(dim=0)
                out.append((f / f.norm()).float().cpu().numpy())
        return np.stack(out)

    def encode_images(
        self, paths: Sequence[Path], batch_size: int = 64
    ) -> tuple[np.ndarray, np.ndarray]:
        """Zwraca (embeddingi znormalizowane [N, D], maska poprawnie wczytanych [N])."""
        embs, ok = [], []
        for start in range(0, len(paths), batch_size):
            tensors, flags = [], []
            for p in paths[start : start + batch_size]:
                try:
                    with Image.open(p) as im:
                        tensors.append(self.preprocess(im.convert("RGB")))
                    flags.append(True)
                except Exception:
                    tensors.append(self.torch.zeros(3, 224, 224))
                    flags.append(False)
            x = self.torch.stack(tensors).to(self.device)
            with (
                self.torch.no_grad(),
                self.torch.autocast(
                    device_type=self.device.split(":")[0], enabled=self.device != "cpu"
                ),
            ):
                f = self.model.encode_image(x)
            f = f.float()
            f = f / f.norm(dim=-1, keepdim=True)
            embs.append(f.cpu().numpy())
            ok.extend(flags)
        return np.concatenate(embs), np.array(ok)

    def class_probs(self, emb: np.ndarray, scale: float = 100.0) -> np.ndarray:
        return softmax(scale * emb @ self.class_text.T)

    def view_probs(self, emb: np.ndarray, scale: float = 100.0) -> np.ndarray:
        return softmax(scale * emb @ self.view_text.T)


def label_rank(probs: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Pozycja etykiety w rankingu CLIP (0 = top-1)."""
    p_label = probs[np.arange(len(labels)), labels]
    return (probs > p_label[:, None]).sum(axis=1)


def is_exterior(view_probs: np.ndarray, view_names: Sequence[str], thr: float = 0.5) -> np.ndarray:
    """False, gdy model jest przekonany (>= thr), że to wnętrze/detal/rysunek/brak auta."""
    ext_idx = list(view_names).index("exterior")
    other = np.delete(view_probs, ext_idx, axis=1).max(axis=1)
    return ~(other >= thr)
