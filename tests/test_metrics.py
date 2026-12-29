import math

import pytest
from metrics import (
    bootstrap_ci,
    evaluate_pipeline,
    mcnemar_exact,
    pairwise_mcnemar,
    percentile,
    resolve_make,
)

GT = [
    {"filename": "a.jpg", "make": "Audi", "model": "A3"},
    {"filename": "b.jpg", "make": "BMW", "model": "3 Series"},
    {"filename": "c.jpg", "make": "Mercedes-Benz", "model": "C-Class"},
    {"filename": "d.jpg", "make": "Ford", "model": "Focus"},
]


def _res(make, model, t=10.0, ok=True):
    return {
        "make": make,
        "model": model,
        "inference_time_ms": t,
        "vram_peak_mb": 100,
        "confidence": 0.9,
        "parse_ok": ok,
    }


def test_resolve_make_aliases():
    assert resolve_make(" Mercedes ") == "mercedes-benz"
    assert resolve_make("VW") == "volkswagen"


def test_perfect():
    res = {r["filename"]: _res(r["make"], r["model"]) for r in GT}
    m = evaluate_pipeline(GT, res)
    assert m["make_accuracy"] == 1.0 and m["full_accuracy"] == 1.0
    assert m["failures"] == 0 and m["parse_failure_rate"] == 0.0


def test_failures_count_as_errors():
    res = {"a.jpg": _res("Audi", "A3"), "b.jpg": None}
    m = evaluate_pipeline(GT, res)
    assert m["n"] == 4 and m["failures"] == 3
    assert m["full_accuracy"] == pytest.approx(0.25)
    assert m["failure_rate"] == pytest.approx(0.75)


def test_make_right_model_wrong():
    res = {r["filename"]: _res(r["make"], "wrong") for r in GT}
    m = evaluate_pipeline(GT, res)
    assert m["make_accuracy"] == 1.0 and m["full_accuracy"] == 0.0


def test_parse_failure_rate():
    res = {r["filename"]: _res(r["make"], r["model"], ok=(i % 2 == 0)) for i, r in enumerate(GT)}
    assert evaluate_pipeline(GT, res)["parse_failure_rate"] == pytest.approx(0.5)


def test_time_stats():
    res = {
        r["filename"]: _res(r["make"], r["model"], t=t)
        for r, t in zip(GT, [10, 20, 30, 1000], strict=True)
    }
    m = evaluate_pipeline(GT, res)
    assert m["time_ms_median"] == 25
    assert m["time_ms_p95"] > m["time_ms_median"]


def test_percentile():
    assert percentile([1, 2, 3, 4, 5], 0.5) == 3
    assert percentile([], 0.5) == 0.0


def test_bootstrap_ci_bounds_and_determinism():
    flags = [1] * 80 + [0] * 20
    lo, hi = bootstrap_ci(flags, seed=1)
    assert 0.7 < lo < 0.8 < hi < 0.9
    assert (lo, hi) == bootstrap_ci(flags, seed=1)
    assert bootstrap_ci([]) == (0.0, 0.0)


def test_mcnemar_identical():
    r = mcnemar_exact([1, 0, 1], [1, 0, 1])
    assert r["p_value"] == 1.0


def test_mcnemar_known_value():
    # b=10, c=0 -> p = 2 * (1/2)^10
    a = [1] * 10 + [0] * 5
    b = [0] * 10 + [0] * 5
    r = mcnemar_exact(a, b)
    assert r["a_only"] == 10 and r["b_only"] == 0
    assert r["p_value"] == pytest.approx(2 * 0.5**10)


def test_mcnemar_length_mismatch():
    with pytest.raises(ValueError):
        mcnemar_exact([1], [1, 0])


def test_pairwise():
    res_a = {r["filename"]: _res(r["make"], r["model"]) for r in GT}
    res_b = {"a.jpg": _res("Audi", "A3")}
    per = {"a": evaluate_pipeline(GT, res_a), "b": evaluate_pipeline(GT, res_b)}
    out = pairwise_mcnemar(per)
    assert len(out) == 1 and out[0]["a_only"] == 3
    assert not math.isnan(out[0]["p_value"])
