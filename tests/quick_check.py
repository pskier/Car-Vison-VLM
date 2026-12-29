"""Szybki test dymny: 3 zdjęcia przez wszystkie dostępne pipeline'y.

Uruchomienie: python tests/quick_check.py
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from run_benchmark import fetch_pipelines, load_ground_truth, predict_image

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")


def main() -> None:
    pipelines = [p["id"] for p in fetch_pipelines(BACKEND_URL)]
    rows = load_ground_truth(Path(__file__).resolve().parents[1] / "dataset" / "test.csv", limit=3)
    for row in rows:
        print(f"\n{row['filename']} (GT: {row['make']} {row['model']})")
        result = predict_image(BACKEND_URL, row["filename"], pipelines)
        for pid in pipelines:
            r = result.get(pid)
            if r is None:
                print(f"  {pid}: BŁĄD")
                continue
            print(
                f"  {pid}: {r.get('make')} {r.get('model')} "
                f"conf={(r.get('confidence') or 0):.2f} time={(r.get('inference_time_ms') or 0):.0f}ms"
            )


if __name__ == "__main__":
    main()
