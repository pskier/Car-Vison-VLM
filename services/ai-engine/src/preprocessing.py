"""Wspólny preprocessing detekcja -> klasyfikacja (używany identycznie w treningu i inferencji)."""

from __future__ import annotations

from collections.abc import Sequence

from PIL import Image

PAD_COLOR = (128, 128, 128)


def select_box(boxes: Sequence[Sequence[float]], confs: Sequence[float]) -> Sequence[float] | None:
    """Wybiera główny obiekt: największe pole * pewność. Brak detekcji -> None."""
    best, best_score = None, -1.0
    for box, conf in zip(boxes, confs, strict=True):
        x1, y1, x2, y2 = box[:4]
        score = max(0.0, x2 - x1) * max(0.0, y2 - y1) * float(conf)
        if score > best_score:
            best, best_score = box, score
    return best


def pad_to_square(image: Image.Image, color: tuple[int, int, int] = PAD_COLOR) -> Image.Image:
    side = max(image.size)
    canvas = Image.new("RGB", (side, side), color)
    canvas.paste(image, ((side - image.size[0]) // 2, (side - image.size[1]) // 2))
    return canvas


def crop_to_square(image: Image.Image, bbox: Sequence[float] | None) -> Image.Image:
    """Przycina do bbox (jeśli jest) i dopełnia do kwadratu szarym tłem."""
    image = image.convert("RGB")
    if bbox is not None:
        w, h = image.size
        x1, y1, x2, y2 = (
            max(0, int(bbox[0])),
            max(0, int(bbox[1])),
            min(w, int(bbox[2])),
            min(h, int(bbox[3])),
        )
        if x2 - x1 >= 8 and y2 - y1 >= 8:
            image = image.crop((x1, y1, x2, y2))
    return pad_to_square(image)
