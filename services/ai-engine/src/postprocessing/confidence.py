"""Pewność VLM liczona wyłącznie po tokenach wartości marki i modelu (nie po całej odpowiedzi)."""

from __future__ import annotations

import re
from collections.abc import Sequence

_VALUE = re.compile(
    r"^[ \t]*(?:brand|make|model)[ \t]*[:\-][ \t]*\**[ \t]*(.+?)[ \t]*$", re.I | re.M
)


def value_token_mask(pieces: Sequence[str]) -> list[bool]:
    """Dla listy tekstów kolejnych tokenów zwraca maskę tokenów wchodzących w wartości `Brand:`/`Model:`.

    Gdy format nie został rozpoznany, maska obejmuje wszystkie tokeny (pewność = średnia z całości).
    """
    text = "".join(pieces)
    spans = [m.span(1) for m in _VALUE.finditer(text)]
    if not spans:
        return [True] * len(pieces)
    mask: list[bool] = []
    pos = 0
    for piece in pieces:
        start, end = pos, pos + len(piece)
        mask.append(end > start and any(start < se and end > ss for ss, se in spans))
        pos = end
    return mask


def masked_mean(probs: Sequence[float], mask: Sequence[bool]) -> float:
    chosen = [p for p, m in zip(probs, mask, strict=True) if m]
    if not chosen:
        chosen = list(probs)
    return float(sum(chosen) / len(chosen)) if chosen else 0.0
