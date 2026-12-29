import importlib.util
import sys
from pathlib import Path

TESTS = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS))
_spec = importlib.util.spec_from_file_location("run_benchmark", TESTS / "run_benchmark.py")
rb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rb)


def test_csv_paths_resolve_to_existing_files():
    rows = rb.load_ground_truth(rb.DATASET_DIR / "test.csv", limit=5)
    assert rows
    for row in rows:
        assert rb.resolve_image_path(row["filename"]).exists(), row["filename"]


def test_no_double_dataset_prefix():
    p = rb.resolve_image_path("dataset/images/audi_a3/0001.jpg")
    assert "dataset/dataset" not in p.as_posix()
