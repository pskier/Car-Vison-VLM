"""Parsowanie odpowiedzi VLM w formacie `Brand: X` / `Model: Y` oraz pomocnicze prompty."""

from __future__ import annotations

import re
import unicodedata

from src.classes import models_by_make

PROMPT_OPEN = (
    "Identify the make (brand) and model of the car in the image.\n"
    "Respond ONLY in exactly this format, with no other text:\n"
    "Brand: <brand>\n"
    "Model: <model>"
)

PROMPT_CLOSED_TEMPLATE = (
    "Identify the make (brand) and model of the car in the image.\n"
    "Choose the answer from this list of 'Brand Model' options:\n{class_list}\n"
    "Respond ONLY in exactly this format, with no other text:\n"
    "Brand: <brand>\n"
    "Model: <model>"
)

PROMPT_BRAND_ONLY = (
    "Look at this car image and identify ONLY the car brand (manufacturer). "
    "Respond with just the brand name, nothing else.\n"
    "Brand:"
)

PROMPT_MODEL_CONSTRAINED_TEMPLATE = (
    "This car is a {brand}. Based on its body shape, size, and design details, "
    "identify the SPECIFIC model name from this list: {model_list}. "
    "Respond with just the model name, nothing else.\n"
    "Model:"
)

BRAND_MODELS: dict[str, str] = {
    make: ", ".join(models) for make, models in models_by_make().items()
}

BRAND_ALIASES_MAP = {
    "mercedes": "Mercedes-Benz",
    "mercedes benz": "Mercedes-Benz",
    "volkswagen": "Volkswagen",
    "vw": "Volkswagen",
}

_BRAND_LINE = re.compile(
    r"^\s*(?:brand|make)\s*[:\-]\s*\**\s*(.+?)\s*$", re.IGNORECASE | re.MULTILINE
)
_MODEL_LINE = re.compile(r"^\s*model\s*[:\-]\s*\**\s*(.+?)\s*$", re.IGNORECASE | re.MULTILINE)
_BAD_BRANDS = {"unknown", "none", "car", "brand", "vehicle", "n/a", "not visible"}
_BAD_MODELS = {"unknown", "model", "name", "car", "vehicle", "n/a", "none", "not visible"}


def class_list_text() -> str:
    return "\n".join(
        f"{make} {model}" for make, models in models_by_make().items() for model in models
    )


def _fold_diacritics(raw: str) -> str:
    """Zamienia znaki diakrytyczne na ASCII (np. 'Škoda' -> 'Skoda'), zamiast je usuwać."""
    decomposed = unicodedata.normalize("NFKD", raw)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def _clean_value(raw: str) -> str:
    return re.sub(r"[^a-zA-Z0-9\s-]", "", _fold_diacritics(raw)).strip()


def parse_brand(text: str) -> str:
    """Zwraca markę z ostatniej linii `Brand:`; gdy jej brak - szuka znanej marki w tekście."""
    matches = _BRAND_LINE.findall(text)
    if matches:
        raw = _clean_value(matches[-1])
        if raw.lower() in _BAD_BRANDS or len(raw) <= 1:
            return "unknown"
        mapped = BRAND_ALIASES_MAP.get(raw.lower())
        return mapped or raw
    lowered = text.lower()
    for brand in BRAND_MODELS:
        if brand.lower() in lowered:
            return brand
    return "unknown"


def parse_model(text: str) -> str:
    """Zwraca model z ostatniej linii `Model:`; gdy jej brak - 'unknown' (bez zgadywania)."""
    matches = _MODEL_LINE.findall(text)
    if matches:
        raw = _clean_value(matches[-1])
        if raw.lower() not in _BAD_MODELS and len(raw) > 1:
            return raw
        return "unknown"
    stripped = text.strip()
    if stripped and "\n" not in stripped and ":" not in stripped and len(stripped.split()) <= 3:
        # odpowiedź jednowyrazowa (tryb dwukrokowy: samo "Golf")
        cleaned = _clean_value(stripped)
        if cleaned.lower() not in _BAD_MODELS and len(cleaned) > 1:
            return cleaned
    return "unknown"


def parse_ok(text: str) -> bool:
    """Czy odpowiedź zawiera obie linie w oczekiwanym formacie (do metryki parse_failure_rate)."""
    return bool(_BRAND_LINE.search(text)) and bool(_MODEL_LINE.search(text))


def clean_response(text: str) -> str:
    text = text.strip()
    text = re.sub(r"\*+", "", text)
    text = re.sub(r"#+", "", text)
    text = re.sub(r"[^\S\r\n]+", " ", text)
    return text.strip()
