"""Wybór zwycięskiej predykcji (czysta logika, bez zależności od bazy)."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

UNKNOWN = {"", "unknown", "none"}


def _known(value: str | None) -> bool:
    return bool(value) and value.strip().lower() not in UNKNOWN  # type: ignore[union-attr]


def pick_winner(preds: Iterable[Any]) -> Any | None:
    """Preferuje wyniki z rozpoznanym modelem, potem najniższy `rank`, potem wyższą pewność.

    Pewność nie jest głównym kryterium: skale pewności różnych pipeline'ów nie są porównywalne
    (Moondream2 zwraca zawsze 1.0).
    """
    candidates = [
        p
        for p in preds
        if getattr(p, "status", "ok") == "ok" and _known(getattr(p, "predicted_make", None))
    ]
    if not candidates:
        return None
    return min(
        candidates,
        key=lambda p: (
            0 if _known(p.predicted_model) else 1,
            p.rank if p.rank is not None else 100,
            -(p.confidence or 0.0),
        ),
    )
