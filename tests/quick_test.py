"""
Szybki test na 3 zdjeciach - sprawdza czy backend i ai-engine dzialaja.
Uruchomienie: python tests/quick_test.py
"""

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from run_batch_test import predict_image

PIPELINES = ["traditional", "multimodal", "qwen_vl"]


def main():
    csv_path = Path(__file__).parent / "test_images" / "front" / "front_test.csv"
    with open(csv_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))[:3]

    for row in rows:
        fname = row["filename"]
        print(f"\n{fname} (GT: {row['make']} {row['model']})")
        result = predict_image(fname, PIPELINES)
        if result:
            for pipe in PIPELINES:
                r = result.get(pipe) or {}
                print(
                    f"  {pipe}: make={r.get('make', '?')} "
                    f"model={r.get('model', '?')} "
                    f"conf={r.get('confidence', 0):.2f} "
                    f"time={r.get('inference_time_ms', 0):.0f}ms"
                )
        else:
            print("  BLAD")


if __name__ == "__main__":
    main()
