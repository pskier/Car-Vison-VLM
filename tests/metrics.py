"""Czyste funkcje metryk (bez sieci i bez matplotlib) - testowalne na CPU."""

from __future__ import annotations

import math
import random
import statistics
from collections import defaultdict
from collections.abc import Sequence
from typing import Any

MAKE_ALIASES = {"mercedes": "mercedes-benz", "mercedes benz": "mercedes-benz", "vw": "volkswagen"}
UNKNOWN = "unknown"


def normalize(s: str | None) -> str:
    return (s or "").strip().lower()


def resolve_make(raw: str | None) -> str:
    cleaned = normalize(raw)
    return MAKE_ALIASES.get(cleaned, cleaned)


def percentile(values: Sequence[float], q: float) -> float:
    """Percentyl metodą najbliższego rankingu z interpolacją liniową."""
    if not values:
        return 0.0
    s = sorted(values)
    pos = (len(s) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def bootstrap_ci(
    flags: Sequence[int], n_boot: int = 2000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float]:
    """Przedział ufności (percentylowy) dla średniej wektora 0/1."""
    n = len(flags)
    if n == 0:
        return (0.0, 0.0)
    rng = random.Random(seed)
    means = sorted(sum(flags[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return (means[int(n_boot * alpha / 2)], means[min(n_boot - 1, int(n_boot * (1 - alpha / 2)))])


def mcnemar_exact(correct_a: Sequence[int], correct_b: Sequence[int]) -> dict[str, float]:
    """Dokładny test McNemara (dwustronny, dwumianowy) dla sparowanych wyników 0/1."""
    if len(correct_a) != len(correct_b):
        raise ValueError("Wektory muszą mieć tę samą długość")
    b = sum(1 for x, y in zip(correct_a, correct_b, strict=True) if x == 1 and y == 0)
    c = sum(1 for x, y in zip(correct_a, correct_b, strict=True) if x == 0 and y == 1)
    n = b + c
    if n == 0:
        return {"a_only": b, "b_only": c, "p_value": 1.0}
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return {"a_only": b, "b_only": c, "p_value": min(1.0, 2 * tail)}


def _f1_mcc(y_true: list[str], y_pred: list[str]) -> dict[str, float]:
    if not y_true:
        return {"f1_macro": 0.0, "f1_weighted": 0.0, "mcc": 0.0}
    try:
        from sklearn.metrics import f1_score, matthews_corrcoef

        return {
            "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
            "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
            "mcc": float(matthews_corrcoef(y_true, y_pred)) if len(set(y_true)) > 1 else 0.0,
        }
    except ImportError:  # sklearn opcjonalny w testach jednostkowych
        return {"f1_macro": float("nan"), "f1_weighted": float("nan"), "mcc": float("nan")}


def evaluate_pipeline(
    ground_truth: Sequence[dict[str, str]],
    results: dict[str, dict | None],
    seed: int = 0,
) -> dict[str, Any]:
    """Ocena jednego pipeline'u.

    Każde zdjęcie z ground_truth wchodzi do mianownika. Brak wyniku (None / brak klucza)
    liczy się jako błąd i jest raportowany osobno w `failures`.
    """
    make_ok: list[int] = []
    full_ok: list[int] = []
    y_true_make, y_pred_make, y_true_full, y_pred_full = [], [], [], []
    per_make: dict[str, list[int]] = defaultdict(list)
    per_model: dict[str, list[int]] = defaultdict(list)
    times: list[float] = []
    vram: list[float] = []
    confs: list[float] = []
    errors: list[dict] = []
    failures = 0
    parse_fail = 0
    answered = 0

    for row in ground_truth:
        fn = row["filename"]
        t_make, t_model = resolve_make(row["make"]), normalize(row["model"])
        key = f"{t_make}_{t_model}"
        res = results.get(fn)
        if res is None:
            failures += 1
            p_make, p_model = "<failure>", "<failure>"
        else:
            answered += 1
            p_make, p_model = resolve_make(res.get("make")), normalize(res.get("model"))
            if res.get("parse_ok") is False:
                parse_fail += 1
            if res.get("inference_time_ms") is not None:
                times.append(float(res["inference_time_ms"]))
            if res.get("vram_peak_mb"):
                vram.append(float(res["vram_peak_mb"]))
            if res.get("confidence") is not None:
                confs.append(float(res["confidence"]))
        m_ok = int(p_make == t_make)
        f_ok = int(m_ok and p_model == t_model)
        make_ok.append(m_ok)
        full_ok.append(f_ok)
        per_make[t_make].append(m_ok)
        per_model[key].append(f_ok)
        y_true_make.append(t_make)
        y_pred_make.append(p_make)
        y_true_full.append(key)
        y_pred_full.append(f"{p_make}_{p_model}")
        if not f_ok:
            errors.append(
                {"filename": fn, "true": key, "pred": f"{p_make}_{p_model}", "failure": res is None}
            )

    n = len(ground_truth)
    make_ci = bootstrap_ci(make_ok, seed=seed)
    full_ci = bootstrap_ci(full_ok, seed=seed)
    mk = _f1_mcc(y_true_make, y_pred_make)
    fl = _f1_mcc(y_true_full, y_pred_full)
    return {
        "n": n,
        "answered": answered,
        "failures": failures,
        "failure_rate": failures / n if n else 0.0,
        "parse_failure_rate": parse_fail / answered if answered else 0.0,
        "make_accuracy": sum(make_ok) / n if n else 0.0,
        "make_accuracy_ci95": list(make_ci),
        "full_accuracy": sum(full_ok) / n if n else 0.0,
        "full_accuracy_ci95": list(full_ci),
        "make_f1_macro": mk["f1_macro"],
        "make_f1_weighted": mk["f1_weighted"],
        "make_mcc": mk["mcc"],
        "full_f1_macro": fl["f1_macro"],
        "full_f1_weighted": fl["f1_weighted"],
        "full_mcc": fl["mcc"],
        "time_ms_mean": statistics.fmean(times) if times else 0.0,
        "time_ms_median": statistics.median(times) if times else 0.0,
        "time_ms_p95": percentile(times, 0.95),
        "vram_peak_mb_mean": statistics.fmean(vram) if vram else 0.0,
        "confidence_mean": statistics.fmean(confs) if confs else 0.0,
        "per_make": {k: sum(v) / len(v) for k, v in per_make.items()},
        "per_model": {k: sum(v) / len(v) for k, v in per_model.items()},
        "make_ok": make_ok,
        "full_ok": full_ok,
        "confidences": confs,
        "y_true_make": y_true_make,
        "y_pred_make": y_pred_make,
        "y_true_full": y_true_full,
        "y_pred_full": y_pred_full,
        "errors": errors,
    }


def pairwise_mcnemar(per_pipeline: dict[str, dict[str, Any]], key: str = "full_ok") -> list[dict]:
    names = list(per_pipeline)
    out = []
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            test = mcnemar_exact(per_pipeline[a][key], per_pipeline[b][key])
            out.append({"a": a, "b": b, "metric": key, **test})
    return out
