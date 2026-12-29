"""Zamiana surowej odpowiedzi tekstowej VLM na znormalizowaną parę (marka, model)."""

from __future__ import annotations

from src.postprocessing.alias_map import normalize_make, normalize_model
from src.postprocessing.parse_utils import parse_brand, parse_model


def interpret(text: str, fuzzy: bool = False) -> tuple[str, str]:
    brand = normalize_make(parse_brand(text), fuzzy=fuzzy)
    if brand == "unknown":
        return "unknown", "unknown"
    model = normalize_model(parse_model(text), brand, fuzzy=fuzzy)
    return brand, model
