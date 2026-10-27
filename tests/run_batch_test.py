# ruff: noqa: PLR0915
import argparse
import csv
import json
import os
import sys
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, matthews_corrcoef

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")
DATASET_DIR = Path(__file__).resolve().parents[1] / "dataset"
CSV_PATH = DATASET_DIR / "test.csv"
REPORTS_BASE_DIR = Path(__file__).parent / "reports"

MAKE_ALIASES = {
    "mercedes": "mercedes-benz",
    "mercedes benz": "mercedes-benz",
}

COLORS = [
    "#2196F3",
    "#FF9800",
    "#4CAF50",
    "#E91E63",
    "#9C27B0",
    "#00BCD4",
    "#FF5722",
    "#795548",
    "#607D8B",
    "#F44336",
]

PIPELINE_CONFIGS: dict[str, dict] = {
    "traditional": {
        "label": "Tradycyjny\n(YOLO+CNN)",
        "color": COLORS[0],
        "task_key": "traditional_task_id",
    },
    "multimodal": {
        "label": "Multimodalny\n(Moondream2)",
        "color": COLORS[1],
        "task_key": "multimodal_task_id",
    },
    "qwen_vl": {
        "label": "VLM\n(Qwen2.5-VL 7B)",
        "color": COLORS[2],
        "task_key": "qwen_vl_task_id",
    },
}

DEFAULT_PIPELINES = ["traditional", "multimodal", "qwen_vl"]


def normalize(s: str) -> str:
    return s.strip().lower()


def load_ground_truth(csv_path: Path) -> list[dict[str, str]]:
    rows = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append(row)
    print(f"Wczytano {len(rows)} adnotacji z {csv_path.name}")
    return rows


def predict_image(filename: str, pipelines: list[str]) -> dict | None:
    filepath = Path(filename)
    if not filepath.exists():
        print(f"  BRAK pliku: {filename}")
        return None

    with open(filepath, "rb") as f:
        img_bytes = f.read()

    try:
        resp = httpx.post(
            f"{BACKEND_URL}/predict",
            files={"file": (filename, img_bytes, "image/jpeg")},
            timeout=30,
        )
        resp.raise_for_status()
    except Exception as e:
        print(f"  Blad wysylania {filename}: {e}")
        return None

    data = resp.json()
    results: dict[str, dict | None] = {}

    for pipe_name in pipelines:
        cfg = PIPELINE_CONFIGS[pipe_name]
        task_key = cfg["task_key"]
        task_id = data.get(task_key)
        if not task_id:
            print(f"  brak task_id dla {pipe_name} w {filename}")
            results[pipe_name] = None
            continue

        for _ in range(30):
            try:
                r = httpx.get(f"{BACKEND_URL}/results/{task_id}", timeout=10)
                rdata = r.json()
                if rdata["status"] == "completed":
                    results[pipe_name] = rdata["result"]
                    break
                if rdata["status"] == "failed":
                    print(f"  {pipe_name} failed for {filename}: {rdata.get('error')}")
                    results[pipe_name] = None
                    break
            except Exception:
                pass
            time.sleep(1)
        else:
            print(f"  {pipe_name} timeout for {filename}")
            results[pipe_name] = None

    return results


def resolve_make(raw: str) -> str:
    cleaned = normalize(raw)
    return MAKE_ALIASES.get(cleaned, cleaned)


def _safe_f1(y_true: list[str], y_pred: list[str], average: str) -> float:
    if not y_true:
        return 0.0
    try:
        return float(f1_score(y_true, y_pred, average=average, zero_division=0))
    except ValueError:
        return 0.0


def _safe_mcc(y_true: list[str], y_pred: list[str]) -> float:
    if len(set(y_true)) < 2:
        return 0.0
    try:
        return float(matthews_corrcoef(y_true, y_pred))
    except ValueError:
        return 0.0


def evaluate(ground_truth: list[dict], all_results: dict[str, dict], pipelines: list[str]) -> dict:
    metrics: dict[str, Any] = {}

    for pipe in pipelines:
        correct_make = 0
        correct_full = 0
        total = 0
        per_make = defaultdict(lambda: {"correct": 0, "total": 0})
        per_model = defaultdict(lambda: {"correct": 0, "total": 0})
        inference_times = []
        vram_peaks = []
        confidences = []
        errors_by_image: list[dict] = []
        y_true_make: list[str] = []
        y_pred_make: list[str] = []
        y_true_full: list[str] = []
        y_pred_full: list[str] = []

        for row in ground_truth:
            filename = row["filename"]
            true_make = resolve_make(row["make"])
            true_model = normalize(row["model"])
            model_key = f"{true_make}_{true_model}"

            if filename not in all_results or all_results[filename] is None:
                continue
            result = all_results[filename].get(pipe)
            if result is None:
                continue

            total += 1
            pred_make = resolve_make(result.get("make", ""))
            pred_model = normalize(result.get("model", ""))
            pred_model_key = f"{pred_make}_{pred_model}"

            y_true_make.append(true_make)
            y_pred_make.append(pred_make)
            y_true_full.append(model_key)
            y_pred_full.append(pred_model_key)

            per_make[true_make]["total"] += 1
            per_model[model_key]["total"] += 1

            if pred_make == true_make:
                correct_make += 1
                per_make[true_make]["correct"] += 1

            if pred_make == true_make and pred_model == true_model:
                correct_full += 1
                per_model[model_key]["correct"] += 1
            else:
                errors_by_image.append(
                    {
                        "filename": filename,
                        "true_make": true_make,
                        "true_model": true_model,
                        "pred_make": pred_make,
                        "pred_model": pred_model,
                    }
                )

            inference_times.append(result.get("inference_time_ms", 0))
            vram_peaks.append(result.get("vram_peak_mb", 0))
            confidences.append(result.get("confidence", 0.0))

        make_acc = correct_make / total if total else 0
        full_acc = correct_full / total if total else 0
        avg_time = sum(inference_times) / len(inference_times) if inference_times else 0
        avg_vram = sum(vram_peaks) / len(vram_peaks) if vram_peaks else 0

        make_labels = sorted(set(y_true_make) | set(y_pred_make))
        full_labels = sorted(set(y_true_full) | set(y_pred_full))

        metrics[pipe] = {
            "total_images": total,
            "make_accuracy": round(make_acc, 4),
            "full_accuracy": round(full_acc, 4),
            "make_f1_macro": round(_safe_f1(y_true_make, y_pred_make, "macro"), 4),
            "make_f1_weighted": round(_safe_f1(y_true_make, y_pred_make, "weighted"), 4),
            "make_mcc": round(_safe_mcc(y_true_make, y_pred_make), 4),
            "full_f1_macro": round(_safe_f1(y_true_full, y_pred_full, "macro"), 4),
            "full_f1_weighted": round(_safe_f1(y_true_full, y_pred_full, "weighted"), 4),
            "full_mcc": round(_safe_mcc(y_true_full, y_pred_full), 4),
            "avg_inference_time_ms": round(avg_time, 2),
            "avg_vram_peak_mb": round(avg_vram, 2),
            "per_make": {k: round(v["correct"] / v["total"], 4) for k, v in per_make.items()},
            "per_model": {k: round(v["correct"] / v["total"], 4) for k, v in per_model.items()},
            "confusion_make": (
                confusion_matrix(y_true_make, y_pred_make, labels=make_labels).tolist()
                if y_true_make
                else []
            ),
            "confusion_make_labels": make_labels,
            "confusion_full": (
                confusion_matrix(y_true_full, y_pred_full, labels=full_labels).tolist()
                if y_true_full
                else []
            ),
            "confusion_full_labels": full_labels,
            "confidences": confidences,
            "error_details": errors_by_image,
        }

    return metrics


def generate_charts(metrics: dict, pipelines: list[str], reports_dir: Path):
    n = len(pipelines)
    cfg = {p: PIPELINE_CONFIGS[p] for p in pipelines}
    pipe_labels = [cfg[p]["label"] for p in pipelines]
    pipe_colors = [cfg[p]["color"] for p in pipelines]

    # Chart 1: Accuracy comparison (grouped bars)
    _, ax = plt.subplots(figsize=(max(8, n * 3), 5))
    x = np.arange(n)
    width = 0.3
    make_accs = [metrics[p]["make_accuracy"] * 100 for p in pipelines]
    full_accs = [metrics[p]["full_accuracy"] * 100 for p in pipelines]
    ax.bar(
        x - width / 2,
        make_accs,
        width,
        label="Accuracy (marka)",
        color=pipe_colors[0] if n <= 3 else "#2196F3",
    )
    ax.bar(
        x + width / 2,
        full_accs,
        width,
        label="Accuracy (marka+model)",
        color=pipe_colors[-1] if n <= 3 else "#FF9800",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(pipe_labels, fontsize=8)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title(f"Porownanie accuracy pipeline'ow (n={metrics[pipelines[0]]['total_images']})")
    ax.legend()
    ax.set_ylim(0, 110)
    for i, (v_make, v_full) in enumerate(zip(make_accs, full_accs, strict=False)):
        ax.text(i - width / 2, v_make + 1.5, f"{v_make:.1f}%", ha="center", fontsize=8)
        ax.text(i + width / 2, v_full + 1.5, f"{v_full:.1f}%", ha="center", fontsize=8)
    plt.tight_layout()
    plt.savefig(reports_dir / "accuracy_comparison.png", dpi=150)
    plt.close()
    print("  Zapisano: accuracy_comparison.png")

    _, ax = plt.subplots(figsize=(max(8, n * 2.5), 5))
    times = [metrics[p]["avg_inference_time_ms"] for p in pipelines]
    bars = ax.bar(range(n), times, color=pipe_colors, width=0.5)
    ax.set_xticks(range(n))
    ax.set_xticklabels(pipe_labels, fontsize=8)
    ax.set_ylabel("Sredni czas (ms)")
    ax.set_title("Sredni czas inferencji")
    for bar, v in zip(bars, times, strict=False):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(times) * 0.02,
            f"{v:.0f} ms",
            ha="center",
            fontsize=9,
        )
    plt.tight_layout()
    plt.savefig(reports_dir / "inference_time.png", dpi=150)
    plt.close()
    print("  Zapisano: inference_time.png")

    # Chart 3: VRAM
    _, ax = plt.subplots(figsize=(max(8, n * 2.5), 5))
    vrams = [metrics[p]["avg_vram_peak_mb"] for p in pipelines]
    bars = ax.bar(range(n), vrams, color=pipe_colors, width=0.5)
    ax.set_xticks(range(n))
    ax.set_xticklabels(pipe_labels, fontsize=8)
    ax.set_ylabel("Srednie VRAM (MB)")
    ax.set_title("Srednie zuzycie VRAM")
    for bar, v in zip(bars, vrams, strict=False):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(vrams) * 0.02,
            f"{v:.0f} MB",
            ha="center",
            fontsize=9,
        )
    plt.tight_layout()
    plt.savefig(reports_dir / "vram_comparison.png", dpi=150)
    plt.close()
    print("  Zapisano: vram_comparison.png")

    # Chart: F1-score i MCC
    _, ax = plt.subplots(figsize=(max(8, n * 3), 5))
    x = np.arange(n)
    width = 0.18
    make_f1 = [metrics[p]["make_f1_macro"] for p in pipelines]
    full_f1 = [metrics[p]["full_f1_macro"] for p in pipelines]
    make_mcc = [metrics[p]["make_mcc"] for p in pipelines]
    full_mcc = [metrics[p]["full_mcc"] for p in pipelines]
    ax.bar(x - 1.5 * width, make_f1, width, label="F1 makro (marka)", color="#2196F3")
    ax.bar(x - 0.5 * width, full_f1, width, label="F1 makro (marka+model)", color="#4CAF50")
    ax.bar(x + 0.5 * width, make_mcc, width, label="MCC (marka)", color="#FF9800")
    ax.bar(x + 1.5 * width, full_mcc, width, label="MCC (marka+model)", color="#E91E63")
    ax.set_xticks(x)
    ax.set_xticklabels(pipe_labels, fontsize=8)
    ax.set_ylabel("Wartosc")
    ax.set_title("F1-score i MCC")
    ax.legend(fontsize=7)
    ax.set_ylim(0, 1.15)
    plt.tight_layout()
    plt.savefig(reports_dir / "f1_mcc_comparison.png", dpi=150)
    plt.close()
    print("  Zapisano: f1_mcc_comparison.png")

    # Chart: Rozklad pewnosci predykcji
    _, axes = plt.subplots(1, n, figsize=(max(12, n * 5), 4), sharey=True, squeeze=False)
    for j, pipe in enumerate(pipelines):
        confs = [c for c in metrics[pipe]["confidences"] if c is not None]
        axes[0][j].hist(confs, bins=20, range=(0, 1), color=pipe_colors[j], alpha=0.8)
        axes[0][j].set_title(cfg[pipe]["label"].replace("\n", " "))
        axes[0][j].set_xlabel("Pewnosc")
    axes[0][0].set_ylabel("Liczba zdjec")
    plt.tight_layout()
    plt.savefig(reports_dir / "confidence_distribution.png", dpi=150)
    plt.close()
    print("  Zapisano: confidence_distribution.png")

    # Chart 4: Per-make accuracy
    all_makes = sorted(set().union(*[set(metrics[p]["per_make"].keys()) for p in pipelines]))
    if all_makes:
        _, ax = plt.subplots(figsize=(14, 7))
        x = np.arange(len(all_makes))
        w = 0.8 / n
        for j, pipe in enumerate(pipelines):
            accs = [metrics[pipe]["per_make"].get(m, 0) * 100 for m in all_makes]
            ax.bar(
                x + w * (j - (n - 1) / 2),
                accs,
                w,
                label=cfg[pipe]["label"].replace("\n", " "),
                color=pipe_colors[j],
            )
        ax.set_xticks(x)
        ax.set_xticklabels(all_makes, rotation=45, ha="right", fontsize=8)
        ax.set_ylabel("Accuracy (%)")
        ax.set_title("Accuracy per marka")
        ax.legend(fontsize=7)
        ax.set_ylim(0, 110)
        plt.tight_layout()
        plt.savefig(reports_dir / "per_make_accuracy.png", dpi=150)
        plt.close()
        print("  Zapisano: per_make_accuracy.png")

    # Chart 5: Per-model accuracy (top 20)
    all_models = sorted(set().union(*[set(metrics[p]["per_model"].keys()) for p in pipelines]))
    if all_models:
        top_models = sorted(
            all_models,
            key=lambda m: max(metrics[p]["per_model"].get(m, 0) for p in pipelines),
            reverse=True,
        )[:30]
        _, ax = plt.subplots(figsize=(16, 8))
        x = np.arange(len(top_models))
        w = 0.8 / n
        for j, pipe in enumerate(pipelines):
            accs = [metrics[pipe]["per_model"].get(m, 0) * 100 for m in top_models]
            ax.bar(
                x + w * (j - (n - 1) / 2),
                accs,
                w,
                label=cfg[pipe]["label"].replace("\n", " "),
                color=pipe_colors[j],
            )
        ax.set_xticks(x)
        ax.set_xticklabels(top_models, rotation=90, ha="right", fontsize=6)
        ax.set_ylabel("Accuracy (%)")
        ax.set_title("Accuracy per model (top 30)")
        ax.legend(fontsize=7)
        ax.set_ylim(0, 110)
        plt.tight_layout()
        plt.savefig(reports_dir / "per_model_accuracy.png", dpi=150)
        plt.close()
        print("  Zapisano: per_model_accuracy.png")

    print("  Wszystkie wykresy wygenerowane.")


def _plot_confusion_matrix(cm, labels: list[str], title: str, path: Path):
    n = len(labels)
    figsize = max(6, n * 0.35)
    _, ax = plt.subplots(figsize=(figsize, figsize))
    im = ax.imshow(cm, cmap="Blues", interpolation="nearest")
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    fontsize = 6 if n <= 30 else 3
    ax.set_xticklabels(labels, rotation=90, fontsize=fontsize)
    ax.set_yticklabels(labels, fontsize=fontsize)
    ax.set_xlabel("Predykcja")
    ax.set_ylabel("Prawda")
    ax.set_title(title)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def save_confusion_matrices(metrics: dict, pipelines: list[str], reports_dir: Path):
    for pipe in pipelines:
        m = metrics[pipe]
        make_labels = m["confusion_make_labels"]
        full_labels = m["confusion_full_labels"]
        label = PIPELINE_CONFIGS[pipe]["label"].replace("\n", " ")

        if make_labels:
            _plot_confusion_matrix(
                m["confusion_make"],
                make_labels,
                f"Macierz pomylek - marka ({label})",
                reports_dir / f"{pipe}_confusion_make.png",
            )
        if full_labels:
            _plot_confusion_matrix(
                m["confusion_full"],
                full_labels,
                f"Macierz pomylek - marka+model ({label})",
                reports_dir / f"{pipe}_confusion_full.png",
            )

        for kind, labels, cm in [
            ("make", make_labels, m["confusion_make"]),
            ("full", full_labels, m["confusion_full"]),
        ]:
            if not labels:
                continue
            csv_path = reports_dir / f"{pipe}_confusion_{kind}.csv"
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["", *labels])
                for row_label, row in zip(labels, cm, strict=True):
                    writer.writerow([row_label, *row])
        print(f"  Zapisano macierze pomylek dla: {pipe}")


def save_results(
    results: dict, metrics: dict, pipelines: list[str], reports_dir: Path, csv_path: Path
):
    gt = load_ground_truth(csv_path)

    csv_rows = []
    header = ["filename", "true_make", "true_model"]
    for p in pipelines:
        header += [f"{p}_make", f"{p}_model", f"{p}_conf", f"{p}_time_ms", f"{p}_vram_mb"]

    for row in gt:
        fname = row["filename"]
        row_data = [fname, row["make"], row["model"]]
        for p in pipelines:
            r = results.get(fname, {}).get(p) or {}
            row_data += [
                r.get("make", ""),
                r.get("model", ""),
                r.get("confidence", ""),
                r.get("inference_time_ms", ""),
                r.get("vram_peak_mb", ""),
            ]
        csv_rows.append(row_data)

    results_csv_path = reports_dir / "results.csv"
    with open(results_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(csv_rows)
    print(f"  Zapisano: {results_csv_path}")

    json_path = reports_dir / "summary.json"
    meta = {
        "run_name": reports_dir.name,
        "timestamp": datetime.now(UTC).isoformat(),
        "pipelines": pipelines,
        "total_images": metrics[pipelines[0]]["total_images"],
        "dataset": csv_path.name,
    }
    # Remove error_details and confusion matrices before saving (they're large)
    exclude_keys = {
        "error_details",
        "confusion_make",
        "confusion_full",
        "confusion_make_labels",
        "confusion_full_labels",
        "confidences",
    }
    clean_metrics = {}
    for p, m in metrics.items():
        clean_metrics[p] = {k: v for k, v in m.items() if k not in exclude_keys}
    clean_metrics["_meta"] = meta
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(clean_metrics, f, indent=2, ensure_ascii=False)
    print(f"  Zapisano: {json_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Batch test — Car Vision VLM")
    parser.add_argument(
        "--pipelines",
        "-p",
        nargs="+",
        choices=list(PIPELINE_CONFIGS.keys()),
        default=DEFAULT_PIPELINES,
        help="Pipeline'y do uruchomienia (domyslnie: traditional, multimodal, qwen_vl)",
    )
    parser.add_argument(
        "--backend-url",
        default=os.getenv("BACKEND_URL", "http://localhost:8000"),
        help="URL backendu",
    )
    parser.add_argument(
        "--csv",
        default=str(CSV_PATH),
        help="Sciezka do pliku CSV z adnotacjami testowymi",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    pipelines = args.pipelines
    backend_url = args.backend_url
    csv_path = Path(args.csv)

    run_name = datetime.now().strftime("%Y%m%d_%H%M%S")
    reports_dir = REPORTS_BASE_DIR / run_name
    reports_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("  BATCH TEST — Car Vision VLM")
    print("=" * 70)
    print(f"  Pipeline'y: {', '.join(pipelines)}")
    print()

    ground_truth = load_ground_truth(csv_path)
    print(f"  Zdjecia: {len(ground_truth)}")
    print(f"  Backend: {backend_url}")
    print()

    try:
        r = httpx.get(f"{backend_url}/health", timeout=5)
        print(f"  Backend: OK {r.json()}")
    except Exception as e:
        print(f"  Backend: ERROR {e}")
        print("  Uruchom: docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d")
        sys.exit(1)
    print()

    all_results: dict[str, dict] = {}
    for i, row in enumerate(ground_truth):
        filename = row["filename"]
        print(f"  [{i + 1}/{len(ground_truth)}] {filename} ...", end=" ")
        result = predict_image(filename, pipelines)
        if result:
            all_results[filename] = result
            parts = []
            for p in pipelines:
                r = result.get(p) or {}
                parts.append(f"{p}={r.get('make', '?')}/{r.get('model', '?')}")
            print(" | ".join(parts))
        else:
            print("ERROR")

    print()
    print(f"  Przetworzono: {len(all_results)}/{len(ground_truth)} zdjec")
    print()

    metrics = evaluate(ground_truth, all_results, pipelines)

    for pipe in pipelines:
        m = metrics[pipe]
        print(f"  [{pipe}]:")
        print(f"     Zdjecia: {m['total_images']}")
        print(f"     Accuracy (marka):       {m['make_accuracy'] * 100:.1f}%")
        print(f"     Accuracy (marka+model): {m['full_accuracy'] * 100:.1f}%")
        print(
            f"     F1 (marka):             {m['make_f1_macro']:.3f} macro / {m['make_f1_weighted']:.3f} weighted"
        )
        print(f"     MCC (marka):            {m['make_mcc']:.3f}")
        print(
            f"     F1 (marka+model):       {m['full_f1_macro']:.3f} macro / {m['full_f1_weighted']:.3f} weighted"
        )
        print(f"     MCC (marka+model):      {m['full_mcc']:.3f}")
        print(f"     Sredni czas:            {m['avg_inference_time_ms']:.0f} ms")
        print(f"     Srednie VRAM:           {m['avg_vram_peak_mb']:.0f} MB")
        print()

    print("  Generowanie wykresow...")
    generate_charts(metrics, pipelines, reports_dir)

    print("  Generowanie macierzy pomylek...")
    save_confusion_matrices(metrics, pipelines, reports_dir)

    print("  Zapis wynikow...")
    save_results(all_results, metrics, pipelines, reports_dir, csv_path)

    print()
    print("=" * 70)
    print("  Batch test zakonczony.")
    print(f"  Wyniki w: {reports_dir}")
    print("=" * 70)


if __name__ == "__main__":
    main()
