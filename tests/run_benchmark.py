"""Benchmark wszystkich pipeline'ów na zbiorze testowym (przez backend).

Uruchomienie: python tests/run_benchmark.py [--pipelines id1 id2 ...] [--limit N]
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).parent))
from metrics import evaluate_pipeline, pairwise_mcnemar

REPO_DIR = Path(__file__).resolve().parents[1]
DATASET_DIR = REPO_DIR / "dataset"
REPORTS_BASE_DIR = Path(__file__).parent / "reports"
POLL_INTERVAL_S = 1.0
REQUEST_TIMEOUT_S = 300


def load_ground_truth(csv_path: Path, limit: int | None = None) -> list[dict[str, str]]:
    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return rows[:limit] if limit else rows


def resolve_image_path(filename: str) -> Path:
    """CSV zawiera ścieżki względem korzenia repozytorium (np. dataset/images/...) lub bezwzględne."""
    p = Path(filename)
    return p if p.is_absolute() else REPO_DIR / p


def fetch_pipelines(backend_url: str) -> list[dict]:
    resp = httpx.get(f"{backend_url}/pipelines", timeout=15)
    resp.raise_for_status()
    return [p for p in resp.json()["pipelines"] if p.get("available")]


def predict_image(backend_url: str, filename: str, pipelines: list[str]) -> dict[str, dict | None]:
    """Zwraca {pipeline_id: wynik | None}. None = błąd/timeout (liczony jako pomyłka)."""
    path = resolve_image_path(filename)
    out: dict[str, dict | None] = dict.fromkeys(pipelines)
    if not path.exists():
        print(f"  BRAK pliku: {path}")
        return out
    try:
        resp = httpx.post(
            f"{backend_url}/predict",
            params={"pipelines": ",".join(pipelines)},
            files={"file": (path.name, path.read_bytes(), "image/jpeg")},
            timeout=60,
        )
        resp.raise_for_status()
        request_id = resp.json()["request_id"]
    except Exception as exc:
        print(f"  Błąd wysyłania {filename}: {exc}")
        return out

    deadline = time.monotonic() + REQUEST_TIMEOUT_S
    data: dict = {}
    while time.monotonic() < deadline:
        try:
            data = httpx.get(f"{backend_url}/requests/{request_id}", timeout=15).json()
            if data.get("complete"):
                break
        except Exception:
            pass
        time.sleep(POLL_INTERVAL_S)
    for pred in data.get("predictions", []):
        if pred["pipeline"] in out and pred.get("status") == "ok":
            out[pred["pipeline"]] = pred
    return out


def save_outputs(
    reports_dir: Path,
    ground_truth: list[dict],
    results: dict[str, dict[str, dict | None]],
    metrics: dict[str, dict],
    pipelines: list[str],
    mcnemar: list[dict],
    meta: dict,
) -> None:
    header = ["filename", "true_make", "true_model"]
    for p in pipelines:
        header += [
            f"{p}__make",
            f"{p}__model",
            f"{p}__conf",
            f"{p}__time_ms",
            f"{p}__vram_mb",
            f"{p}__parse_ok",
        ]
    with open(reports_dir / "results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        for row in ground_truth:
            line = [row["filename"], row["make"], row["model"]]
            for p in pipelines:
                r = results.get(row["filename"], {}).get(p) or {}
                line += [
                    r.get("make", ""), r.get("model", ""), r.get("confidence", ""),
                    r.get("inference_time_ms", ""), r.get("vram_peak_mb", ""), r.get("parse_ok", ""),
                ]  # fmt: skip
            w.writerow(line)

    heavy = {
        "make_ok",
        "full_ok",
        "confidences",
        "y_true_make",
        "y_pred_make",
        "y_true_full",
        "y_pred_full",
    }
    summary = {p: {k: v for k, v in m.items() if k not in heavy} for p, m in metrics.items()}
    summary["_mcnemar_full"] = mcnemar
    summary["_meta"] = meta
    with open(reports_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)


def make_charts(reports_dir: Path, metrics: dict[str, dict], labels: dict[str, str]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    names = list(metrics)
    x = np.arange(len(names))
    tick = [labels.get(n, n).replace(" ", "\n", 1) for n in names]

    # accuracy z przedziałami ufności
    _, ax = plt.subplots(figsize=(max(8, len(names) * 1.6), 5))
    w = 0.38
    for off, key, lab in ((-w / 2, "make", "marka"), (w / 2, "full", "marka+model")):
        vals = np.array([metrics[n][f"{key}_accuracy"] * 100 for n in names])
        lo = np.array([metrics[n][f"{key}_accuracy_ci95"][0] * 100 for n in names])
        hi = np.array([metrics[n][f"{key}_accuracy_ci95"][1] * 100 for n in names])
        ax.bar(x + off, vals, w, yerr=[vals - lo, hi - vals], capsize=3, label=f"Accuracy ({lab})")
    ax.set_xticks(x)
    ax.set_xticklabels(tick, fontsize=7)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 105)
    ax.set_title(f"Accuracy z 95% CI (bootstrap), n={metrics[names[0]]['n']}")
    ax.legend()
    plt.tight_layout()
    plt.savefig(reports_dir / "accuracy_comparison.png", dpi=150)
    plt.close()

    # czas: mediana i p95
    _, ax = plt.subplots(figsize=(max(8, len(names) * 1.6), 5))
    ax.bar(x - w / 2, [metrics[n]["time_ms_median"] for n in names], w, label="mediana")
    ax.bar(x + w / 2, [metrics[n]["time_ms_p95"] for n in names], w, label="p95")
    ax.set_xticks(x)
    ax.set_xticklabels(tick, fontsize=7)
    ax.set_ylabel("Czas inferencji (ms)")
    ax.set_yscale("log")
    ax.legend()
    plt.tight_layout()
    plt.savefig(reports_dir / "inference_time.png", dpi=150)
    plt.close()

    # VRAM
    _, ax = plt.subplots(figsize=(max(8, len(names) * 1.6), 5))
    ax.bar(x, [metrics[n]["vram_peak_mb_mean"] for n in names])
    ax.set_xticks(x)
    ax.set_xticklabels(tick, fontsize=7)
    ax.set_ylabel("VRAM: model + narzut (MB)")
    plt.tight_layout()
    plt.savefig(reports_dir / "vram_comparison.png", dpi=150)
    plt.close()

    # macierze pomyłek dla marek
    try:
        from sklearn.metrics import confusion_matrix
    except ImportError:
        return
    for n in names:
        m = metrics[n]
        labs = sorted(set(m["y_true_make"]) | set(m["y_pred_make"]))
        cm = confusion_matrix(m["y_true_make"], m["y_pred_make"], labels=labs)
        _, ax = plt.subplots(figsize=(max(6, len(labs) * 0.4),) * 2)
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(labs)))
        ax.set_yticks(range(len(labs)))
        ax.set_xticklabels(labs, rotation=90, fontsize=6)
        ax.set_yticklabels(labs, fontsize=6)
        ax.set_xlabel("Predykcja")
        ax.set_ylabel("Prawda")
        ax.set_title(f"Macierz pomyłek (marka): {labels.get(n, n)}", fontsize=8)
        plt.tight_layout()
        plt.savefig(reports_dir / f"{n}_confusion_make.png", dpi=150)
        plt.close()


def parse_args():
    ap = argparse.ArgumentParser(description="Benchmark Car Vision VLM")
    ap.add_argument(
        "--pipelines", "-p", nargs="+", help="Id pipeline'ów (domyślnie wszystkie dostępne)"
    )
    ap.add_argument("--backend-url", default=os.getenv("BACKEND_URL", "http://localhost:8000"))
    ap.add_argument("--csv", default=str(DATASET_DIR / "test.csv"))
    ap.add_argument(
        "--limit", type=int, default=None, help="Tylko N pierwszych zdjęć (szybki test)"
    )
    ap.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Równoległe zapytania (1 = pomiar czasu bez rywalizacji o GPU)",
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    backend = args.backend_url
    try:
        available = fetch_pipelines(backend)
    except Exception as exc:
        print(f"Backend niedostępny ({exc}). Uruchom: make up-gpu")
        sys.exit(1)
    labels = {p["id"]: p["label"] for p in available}
    pipelines = args.pipelines or list(labels)
    unknown = [p for p in pipelines if p not in labels]
    if unknown:
        print(f"Niedostępne pipeline'y: {unknown}. Dostępne: {list(labels)}")
        sys.exit(2)

    gt = load_ground_truth(Path(args.csv), args.limit)
    run_name = datetime.now().strftime("%Y%m%d_%H%M%S")
    reports_dir = REPORTS_BASE_DIR / run_name
    reports_dir.mkdir(parents=True, exist_ok=True)
    print(f"Benchmark: {len(gt)} zdjęć, pipeline'y: {', '.join(pipelines)}")

    results: dict[str, dict[str, dict | None]] = {}

    def work(item: tuple[int, dict]):
        i, row = item
        res = predict_image(backend, row["filename"], pipelines)
        ok = sum(r is not None for r in res.values())
        print(f"  [{i + 1}/{len(gt)}] {row['filename']}: {ok}/{len(pipelines)} wyników")
        return row["filename"], res

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        for fn, res in ex.map(work, enumerate(gt)):
            results[fn] = res

    metrics = {
        p: evaluate_pipeline(gt, {fn: r.get(p) for fn, r in results.items()}) for p in pipelines
    }
    mcn = pairwise_mcnemar(metrics, "full_ok")
    for p in pipelines:
        m = metrics[p]
        print(
            f"[{p}] make {m['make_accuracy']:.1%} full {m['full_accuracy']:.1%} "
            f"(CI {m['full_accuracy_ci95'][0]:.1%}-{m['full_accuracy_ci95'][1]:.1%}) "
            f"median {m['time_ms_median']:.0f} ms p95 {m['time_ms_p95']:.0f} ms "
            f"failures {m['failures']} parse_fail {m['parse_failure_rate']:.1%}"
        )
    meta = {
        "run_name": run_name,
        "timestamp": datetime.now(timezone.utc).isoformat(),  # noqa: UP017
        "pipelines": pipelines,
        "labels": labels,
        "dataset": Path(args.csv).name,
        "n": len(gt),
        "workers": args.workers,
    }
    save_outputs(reports_dir, gt, results, metrics, pipelines, mcn, meta)
    make_charts(reports_dir, metrics, labels)
    print(f"Wyniki w: {reports_dir}")


if __name__ == "__main__":
    main()
