"""Pula przykładów few-shot (wyłącznie ze zbioru treningowego) i deterministyczne losowanie."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

from PIL import Image


@dataclass(frozen=True)
class Exemplar:
    label_id: int
    make: str
    model: str
    file: str
    source: str = ""  # ścieżka oryginału w zbiorze (identyfikowalność)


def load_manifest(pool_dir: Path) -> list[Exemplar]:
    path = pool_dir / "exemplars.json"
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    return [Exemplar(**row) for row in data["exemplars"]]


def sample_exemplars(pool: list[Exemplar], k: int, draw: int, seed: int) -> list[Exemplar]:
    """Losuje k przykładów z różnych marek; wynik zależy tylko od (seed, draw, k)."""
    if k <= 0:
        return []
    rng = random.Random(f"{seed}:{draw}:{k}")
    by_make: dict[str, list[Exemplar]] = {}
    for ex in pool:
        by_make.setdefault(ex.make, []).append(ex)
    makes = sorted(by_make)
    if k > len(makes):
        raise ValueError(f"k={k} większe niż liczba marek w puli ({len(makes)})")
    chosen_makes = rng.sample(makes, k)
    return [rng.choice(sorted(by_make[m], key=lambda e: e.label_id)) for m in chosen_makes]


class ExemplarPool:
    def __init__(self, pool_dir: Path):
        self.dir = pool_dir
        self.items = load_manifest(pool_dir)
        self._images: dict[str, Image.Image] = {}

    def __bool__(self) -> bool:
        return bool(self.items)

    def image(self, ex: Exemplar) -> Image.Image:
        if ex.file not in self._images:
            self._images[ex.file] = Image.open(self.dir / ex.file).convert("RGB")
        return self._images[ex.file]

    def sample(self, k: int, draw: int, seed: int) -> list[tuple[Exemplar, Image.Image]]:
        return [(ex, self.image(ex)) for ex in sample_exemplars(self.items, k, draw, seed)]
