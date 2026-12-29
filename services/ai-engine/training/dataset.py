"""Zbiór CNN: ten sam preprocessing co w inferencji (crop YOLO -> kwadrat -> transformacja timm)."""

import csv
from pathlib import Path

import torch
from config import CROPS_DIR, ROOT
from PIL import Image
from torch.utils.data import Dataset


def resolve_path(filename: str, use_crops: bool) -> Path:
    """Ścieżka względna z CSV; przy use_crops podmieniana na wersję przyciętą (make_crops.py)."""
    rel = Path(filename)
    if use_crops:
        try:
            rel = rel.relative_to("dataset/images")
        except ValueError:
            rel = Path(rel.name)
        return CROPS_DIR / rel
    return ROOT / rel


class CarDataset(Dataset):
    def __init__(self, csv_path: Path, transform, use_crops: bool = True):
        self.transform = transform
        self.samples: list[tuple[Path, int]] = []
        with open(csv_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                self.samples.append(
                    (resolve_path(row["filename"], use_crops), int(row["label_id"]))
                )
        missing = [p for p, _ in self.samples if not p.exists()]
        if missing:
            hint = " Uruchom training/make_crops.py." if use_crops else ""
            raise FileNotFoundError(f"Brak {len(missing)} plików (np. {missing[0]}).{hint}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")  # uszkodzony plik = jawny błąd, nie szary obraz
        return self.transform(img), torch.tensor(label, dtype=torch.long)
