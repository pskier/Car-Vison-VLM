"""Jedyne źródło prawdy o klasach (marka, model). Dane w classes.json (kolejność = label_id)."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

CLASSES_PATH = Path(__file__).resolve().parent / "classes.json"


@lru_cache(maxsize=1)
def load_classes(path: Path | None = None) -> tuple[tuple[str, str], ...]:
    data = json.loads((path or CLASSES_PATH).read_text(encoding="utf-8"))
    return tuple((c["make"], c["model"]) for c in data["classes"])


def class_list() -> list[tuple[str, str]]:
    return list(load_classes())


def makes() -> list[str]:
    seen: list[str] = []
    for make, _ in load_classes():
        if make not in seen:
            seen.append(make)
    return seen


def models_by_make() -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for make, model in load_classes():
        out.setdefault(make, []).append(model)
    return out


def canonicalize(make: str, model: str) -> tuple[str, str]:
    """Zamienia znormalizowane (małe litery) nazwy na kanoniczne z listy klas, jeśli pasują."""
    mk, md = make.strip().lower(), model.strip().lower()
    for cm, cd in load_classes():
        if cm.lower() == mk and cd.lower() == md:
            return cm, cd
    canon_make = next((cm for cm in makes() if cm.lower() == mk), make)
    return canon_make, model
