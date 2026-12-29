"""Buduje train/val/test.csv z oczyszczonego zbioru (wynik audit_dataset.py + decisions.txt).

Zasady usuwania:
  - kolejne kopie duplikatu w tej samej klasie (zawsze),
  - duplikaty z różnymi etykietami: jeśli istnieje decisions.txt, obowiązuje on (zdjęcie odznaczone
    w przeglądzie zostaje); bez decisions.txt usuwane są wszystkie kopie,
  - niska jakość (bok < 300 px lub plik < 15 KB) - domyślnie, wyłącz: --keep-low-quality;
    dziwne proporcje są tylko flagowane w przeglądzie, nie usuwane automatycznie,
  - zdjęcia z decisions.txt.
Podział per klasa, deterministyczny (seed), stratyfikowany: val-per-class i test-per-class zdjęć na klasę.
Poprzednie CSV trafiają do dataset/_backup_csv/<znacznik czasu>/.
"""

from __future__ import annotations

import argparse
import csv
import random
import shutil
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from clip_verify import load_classes

ROOT = Path(__file__).resolve().parents[1]
MIN_TRAIN_PER_CLASS = 15


def slug(make: str, model: str) -> str:
    return f"{make.lower()}_{model.lower()}".replace(" ", "_").replace("-", "_")


def split_counts(n: int, val_n: int, test_n: int) -> tuple[int, int]:
    """Liczby (val, test) dla klasy o n zdjęciach; skaluje proporcjonalnie, gdy klasa jest za mała."""
    if n >= val_n + test_n + MIN_TRAIN_PER_CLASS:
        return val_n, test_n
    held = max(0, n - MIN_TRAIN_PER_CLASS)
    total = val_n + test_n
    v = round(held * val_n / total)
    return v, held - v


def split_per_class(
    files_by_class: dict[str, list[str]], val_n: int, test_n: int, seed: int
) -> dict[str, dict[str, list[str]]]:
    out: dict[str, dict[str, list[str]]] = {}
    for cls, class_files in files_by_class.items():
        files = sorted(class_files)
        random.Random(f"{seed}:{cls}").shuffle(files)
        v, t = split_counts(len(files), val_n, test_n)
        out[cls] = {"test": files[:t], "val": files[t : t + v], "train": files[t + v :]}
    return out


def select_kept(
    rows: list[dict[str, str]],
    decisions: set[str] | None,
    drop_low_quality: bool,
) -> tuple[list[dict[str, str]], dict[str, int]]:
    kept, stats = [], {"dup_extra": 0, "dup_conflict": 0, "low_quality": 0, "decisions": 0}
    for r in rows:
        if r["dup_extra_copy"] == "1":
            stats["dup_extra"] += 1
            continue
        if r["dup_conflict"] == "1" and decisions is None:
            stats["dup_conflict"] += 1
            continue
        if drop_low_quality and "1" in (r["low_res"], r["tiny_file"]):
            stats["low_quality"] += 1
            continue
        if decisions is not None and r["filename"] in decisions:
            stats["decisions"] += 1
            continue
        kept.append(r)
    return kept, stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit", default=str(ROOT / "dataset" / "audit" / "audit_report.csv"))
    ap.add_argument("--decisions", default=str(ROOT / "dataset" / "audit" / "decisions.txt"))
    ap.add_argument("--val-per-class", type=int, default=6)
    ap.add_argument("--test-per-class", type=int, default=12)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--keep-low-quality", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="tylko statystyki, bez zapisu")
    args = ap.parse_args()

    with open(args.audit, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    dec_path = Path(args.decisions)
    decisions = (
        {ln.strip() for ln in dec_path.read_text(encoding="utf-8").splitlines() if ln.strip()}
        if dec_path.exists()
        else None
    )
    print(
        "decisions.txt:",
        f"{len(decisions)} wpisów"
        if decisions is not None
        else "brak (usuwam konflikty duplikatów automatycznie)",
    )

    kept, stats = select_kept(rows, decisions, not args.keep_low_quality)
    print(f"Zostaje {len(kept)} z {len(rows)} zdjęć; usunięto: {stats}")

    classes = load_classes()
    label_of = {slug(m, c): (i, m, c) for i, (m, c) in enumerate(classes)}
    by_class: dict[str, list[str]] = {s: [] for s in label_of}
    for r in kept:
        by_class[r["label"]].append(r["filename"])
    empty = [c for c, v in by_class.items() if not v]
    if empty:
        sys.exit(f"Klasy bez zdjęć po czyszczeniu: {empty}")

    splits = split_per_class(by_class, args.val_per_class, args.test_per_class, args.seed)
    totals = {k: sum(len(s[k]) for s in splits.values()) for k in ("train", "val", "test")}
    smallest = min(len(v["train"]) for v in splits.values())
    print(f"Podział: {totals}; najmniej train/klasa: {smallest}")
    if args.dry_run:
        return

    ds = ROOT / "dataset"
    backup = ds / "_backup_csv" / datetime.now().strftime("%Y%m%d_%H%M%S")
    backup.mkdir(parents=True, exist_ok=True)
    for name in ("train", "val", "test"):
        if (ds / f"{name}.csv").exists():
            shutil.copy2(ds / f"{name}.csv", backup / f"{name}.csv")
    for name in ("train", "val", "test"):
        with open(ds / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["filename", "make", "model", "label_id"])
            for cls, parts in splits.items():
                idx, make, model = label_of[cls]
                for fn in sorted(parts[name]):
                    w.writerow([fn, make, model, idx])
    print(f"Zapisano train/val/test.csv; kopia poprzednich w {backup}")


if __name__ == "__main__":
    main()
