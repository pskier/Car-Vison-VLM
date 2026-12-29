"""Mapowanie (marka, model) -> slugi URL Otomoto. Czysta logika, bez zależności od Playwright."""

from __future__ import annotations

import re
import unicodedata

UNKNOWN = {"", "unknown", "none"}

# Wyjątki, w których slug różni się od zwykłego slugify(nazwa).
MAKE_EXCEPTIONS: dict[str, str] = {}

MODEL_EXCEPTIONS: dict[tuple[str, str], str] = {
    ("bmw", "1-series"): "seria-1",
    ("bmw", "2-series"): "seria-2",
    ("bmw", "3-series"): "seria-3",
    ("bmw", "4-series"): "seria-4",
    ("bmw", "5-series"): "seria-5",
    ("bmw", "7-series"): "seria-7",
    ("mercedes-benz", "a-class"): "a-klasa",
    ("mercedes-benz", "c-class"): "c-klasa",
    ("mercedes-benz", "e-class"): "e-klasa",
    ("mercedes-benz", "s-class"): "s-klasa",
    ("mercedes-benz", "glc"): "glc-klasa",
    ("mercedes-benz", "gle"): "gle-klasa",
}


def slugify(text: str) -> str:
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def is_known(value: str | None) -> bool:
    return bool(value) and value.strip().lower() not in UNKNOWN  # type: ignore[union-attr]


def to_slugs(make: str, model: str) -> tuple[str, str]:
    make_slug = MAKE_EXCEPTIONS.get(slugify(make), slugify(make))
    model_key = slugify(model)
    return make_slug, MODEL_EXCEPTIONS.get((make_slug, model_key), model_key)


def build_url(make: str, model: str | None, page: int = 1) -> str:
    """Gdy model nieznany, szukamy po samej marce (zamiast po slugu 'unknown')."""
    make_slug, model_slug = to_slugs(make, model or "")
    path = f"https://www.otomoto.pl/osobowe/{make_slug}"
    if is_known(model):
        path += f"/{model_slug}"
    return f"{path}?page={page}"
