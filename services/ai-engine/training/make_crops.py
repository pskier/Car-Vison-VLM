"""Przycina zdjęcia YOLOv10x tak samo jak w inferencji (select_box + crop_to_square).

Użycie (z katalogu training/): python make_crops.py
Wynik: dataset/crops/<klasa>/<plik>.jpg. Trening CNN używa ich domyślnie (--no-crops wyłącza).
"""

import argparse
import csv
from pathlib import Path

from config import CROPS_DIR, DATASET_DIR, ROOT
from PIL import Image
from src.preprocessing import crop_to_square, select_box
from tqdm import tqdm
from ultralytics import YOLO

VEHICLE_CLASSES = [2, 3, 5, 7]
DET_CONF = 0.25


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()

    detector = YOLO("yolov10x.pt")
    detector.to(args.device)

    rows: list[str] = []
    for split in ("train", "val", "test"):
        with open(DATASET_DIR / f"{split}.csv", newline="", encoding="utf-8") as f:
            rows += [r["filename"] for r in csv.DictReader(f)]

    stats = {"detected": 0, "fallback": 0}
    for start in tqdm(range(0, len(rows), args.batch), desc="Crops"):
        batch = rows[start : start + args.batch]
        images = [Image.open(ROOT / f).convert("RGB") for f in batch]
        results = detector(
            images, classes=VEHICLE_CLASSES, conf=DET_CONF, verbose=False, device=args.device
        )
        for filename, image, res in zip(batch, images, results, strict=True):
            box = None
            if res.boxes is not None and len(res.boxes) > 0:
                box = select_box(res.boxes.xyxy.cpu().tolist(), res.boxes.conf.cpu().tolist())
            stats["detected" if box is not None else "fallback"] += 1
            out = CROPS_DIR / Path(filename).relative_to("dataset/images")
            out.parent.mkdir(parents=True, exist_ok=True)
            crop_to_square(image, box).save(out, quality=95)
    print(f"Gotowe: {stats} -> {CROPS_DIR}")


if __name__ == "__main__":
    main()
