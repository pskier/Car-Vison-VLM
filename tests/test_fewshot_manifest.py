from pathlib import Path

from src.classes import class_list
from src.fewshot import load_manifest, sample_exemplars

POOL = Path(__file__).resolve().parents[1] / "services" / "ai-engine" / "src" / "fewshot_pool"


def test_real_manifest_loads_and_files_exist():
    items = load_manifest(POOL)
    assert len(items) == len(class_list())
    for ex in items:
        assert (POOL / ex.file).exists()


def test_exemplars_come_from_train_only():
    import csv

    root = POOL.parents[3]
    with open(root / "dataset" / "test.csv", newline="", encoding="utf-8") as f:
        test_files = {r["filename"] for r in csv.DictReader(f)}
    with open(root / "dataset" / "val.csv", newline="", encoding="utf-8") as f:
        val_files = {r["filename"] for r in csv.DictReader(f)}
    for ex in load_manifest(POOL):
        assert ex.source not in test_files and ex.source not in val_files


def test_sampling_is_deterministic_and_distinct_makes():
    items = load_manifest(POOL)
    a = sample_exemplars(items, 3, draw=0, seed=42)
    assert a == sample_exemplars(items, 3, draw=0, seed=42)
    assert len({e.make for e in a}) == 3
