from run_batch_test import _safe_f1, _safe_mcc, evaluate


def test_safe_f1_perfect():
    assert _safe_f1(["a", "b", "c"], ["a", "b", "c"], "macro") == 1.0


def test_safe_f1_empty():
    assert _safe_f1([], [], "macro") == 0.0


def test_safe_mcc_perfect():
    assert _safe_mcc(["a", "b", "c"], ["a", "b", "c"]) == 1.0


def test_safe_mcc_single_class():
    assert _safe_mcc(["a", "a"], ["a", "a"]) == 0.0


def test_evaluate_perfect():
    gt = [
        {"filename": "a.jpg", "make": "Audi", "model": "A3"},
        {"filename": "b.jpg", "make": "BMW", "model": "3 Series"},
    ]
    results = {
        "a.jpg": {
            "traditional": {
                "make": "Audi",
                "model": "A3",
                "confidence": 0.9,
                "inference_time_ms": 10,
                "vram_peak_mb": 100,
            },
        },
        "b.jpg": {
            "traditional": {
                "make": "BMW",
                "model": "3 Series",
                "confidence": 0.8,
                "inference_time_ms": 12,
                "vram_peak_mb": 110,
            },
        },
    }
    metrics = evaluate(gt, results, ["traditional"])
    m = metrics["traditional"]
    assert m["total_images"] == 2
    assert m["make_accuracy"] == 1.0
    assert m["full_accuracy"] == 1.0
    assert m["make_f1_macro"] == 1.0
    assert m["make_mcc"] == 1.0
