"""Buduje pulę przykładów few-shot: po jednym zdjęciu na klasę, wyłącznie z train.csv.

Użycie: python scripts/build_fewshot_pool.py [--seed 42] [--max-side 448]
Wynik: services/ai-engine/src/fewshot_pool/{exemplars.json, *.jpg} (trafia do obrazu Dockera).
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
POOL = ROOT / "services" / "ai-engine" / "src" / "fewshot_pool"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-side", type=int, default=448)
    ap.add_argument("--min-side", type=int, default=300, help="odrzuć zdjęcia o krótszym boku")
    args = ap.parse_args()

    with open(ROOT / "dataset" / "train.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    with open(ROOT / "dataset" / "test.csv", newline="", encoding="utf-8") as f:
        test_files = {r["filename"] for r in csv.DictReader(f)}

    by_label: dict[int, list[dict[str, str]]] = {}
    for r in rows:
        by_label.setdefault(int(r["label_id"]), []).append(r)

    rng = random.Random(args.seed)
    POOL.mkdir(parents=True, exist_ok=True)
    manifest = []
    for label_id in sorted(by_label):
        candidates = by_label[label_id][:]
        rng.shuffle(candidates)
        chosen = None
        for r in candidates:
            if r["filename"] in test_files:
                continue
            img = Image.open(ROOT / r["filename"]).convert("RGB")
            if min(img.size) >= args.min_side:
                chosen = (r, img)
                break
        if chosen is None:
            raise SystemExit(f"Brak odpowiedniego zdjęcia dla label_id={label_id}")
        r, img = chosen
        img.thumbnail((args.max_side, args.max_side))
        name = f"{label_id:02d}.jpg"
        img.save(POOL / name, quality=90)
        manifest.append(
            {
                "label_id": label_id,
                "make": r["make"],
                "model": r["model"],
                "file": name,
                "source": r["filename"],
            }
        )
    (POOL / "exemplars.json").write_text(
        json.dumps({"seed": args.seed, "exemplars": manifest}, indent=1, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Zapisano {len(manifest)} przykładów w {POOL}")


if __name__ == "__main__":
    main()
