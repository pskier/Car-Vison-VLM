# ruff: noqa: PLR0915
import csv
import json
import os
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import httpx
import matplotlib.pyplot as plt
import numpy as np

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")
DATASET_DIR = Path(__file__).parent / "test_images" / "front"
CSV_PATH = DATASET_DIR / "front_test.csv"
REPORTS_BASE_DIR = Path(__file__).parent / "reports"


def load_ground_truth(csv_path: Path) -> list[dict]:
    """Wczytaj CSV z adnotacjami."""
    rows = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    print(f"Wczytano {len(rows)} adnotacji z {csv_path.name}")
    return rows


def predict_image(filename: str) -> dict | None:
    """Wyslij zdjecie do backendu, zwroc wyniki obu pipeline'ow."""
    filepath = DATASET_DIR / filename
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

    results = {}
    for task_key, pipe_name in [
        ("traditional_task_id", "traditional"),
        ("multimodal_task_id", "multimodal"),
    ]:
        task_id = data[task_key]
        for _attempt in range(30):
            try:
                r = httpx.get(f"{BACKEND_URL}/results/{task_id}", timeout=10)
                rdata = r.json()
                if rdata["status"] == "completed":
                    results[pipe_name] = rdata["result"]
                    break
                elif rdata["status"] == "failed":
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


def normalize(s: str) -> str:
    """Normalizuj string do porownania."""
    return s.strip().lower()


def evaluate(ground_truth: list[dict], all_results: dict) -> dict:
    pipeline_names = ["traditional", "multimodal"]
    metrics = {}

    for pipe in pipeline_names:
        correct_make = 0
        correct_full = 0
        total = 0
        per_make = defaultdict(lambda: {"correct": 0, "total": 0})
        per_model = defaultdict(lambda: {"correct": 0, "total": 0})
        inference_times = []
        vram_peaks = []

        for row in ground_truth:
            filename = row["filename"]
            make_aliases = {
                "mercedes": "mercedes-benz",
                "mercedes-benz": "mercedes-benz",
            }
            true_make = make_aliases.get(normalize(row["make"]), normalize(row["make"]))
            true_model = normalize(row["model"])

            if filename not in all_results or all_results[filename] is None:
                continue
            result = all_results[filename].get(pipe)
            if result is None:
                continue

            total += 1
            pred_make = make_aliases.get(
                normalize(result.get("make", "")), normalize(result.get("make", ""))
            )
            pred_model = normalize(result.get("model", ""))

            per_make[true_make]["total"] += 1
            per_model[f"{true_make}_{true_model}"]["total"] += 1

            if pred_make == true_make:
                correct_make += 1
                per_make[true_make]["correct"] += 1

            if pred_make == true_make and pred_model == true_model:
                correct_full += 1
                per_model[f"{true_make}_{true_model}"]["correct"] += 1

            inference_times.append(result.get("inference_time_ms", 0))
            vram_peaks.append(result.get("vram_peak_mb", 0))

        make_acc = correct_make / total if total else 0
        full_acc = correct_full / total if total else 0
        avg_time = sum(inference_times) / len(inference_times) if inference_times else 0
        avg_vram = sum(vram_peaks) / len(vram_peaks) if vram_peaks else 0

        metrics[pipe] = {
            "total_images": total,
            "make_accuracy": round(make_acc, 4),
            "full_accuracy": round(full_acc, 4),
            "avg_inference_time_ms": round(avg_time, 2),
            "avg_vram_peak_mb": round(avg_vram, 2),
            "per_make": {k: round(v["correct"] / v["total"], 4) for k, v in per_make.items()},
            "per_model": {k: round(v["correct"] / v["total"], 4) for k, v in per_model.items()},
        }

    return metrics


def generate_charts(metrics: dict, reports_dir: Path):
    pipe_labels = ["Tradycyjny\n(YOLO+CNN)", "Multimodalny\n(Moondream2)"]
    colors = ["#2196F3", "#FF9800"]

    _, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(2)
    width = 0.3
    make_accs = [
        metrics["traditional"]["make_accuracy"] * 100,
        metrics["multimodal"]["make_accuracy"] * 100,
    ]
    full_accs = [
        metrics["traditional"]["full_accuracy"] * 100,
        metrics["multimodal"]["full_accuracy"] * 100,
    ]
    ax.bar(x - width / 2, make_accs, width, label="Accuracy (marka)", color=colors[0])
    ax.bar(x + width / 2, full_accs, width, label="Accuracy (marka+model)", color=colors[1])
    ax.set_xticks(x)
    ax.set_xticklabels(pipe_labels)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Porownanie accuracy pipeline'ow")
    ax.legend()
    ax.set_ylim(0, 105)
    for i, v in enumerate(make_accs):
        ax.text(i - width / 2, v + 1, f"{v:.1f}%", ha="center", fontsize=9)
    for i, v in enumerate(full_accs):
        ax.text(i + width / 2, v + 1, f"{v:.1f}%", ha="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(reports_dir / "accuracy_comparison.png", dpi=150)
    plt.close()
    print("  Zapisano: accuracy_comparison.png")

    # Wykres 2: Inference time
    _, ax = plt.subplots(figsize=(8, 5))
    times = [
        metrics["traditional"]["avg_inference_time_ms"],
        metrics["multimodal"]["avg_inference_time_ms"],
    ]
    bars = ax.bar(pipe_labels, times, color=colors, width=0.5)
    ax.set_ylabel("Sredni czas (ms)")
    ax.set_title("Sredni czas inferencji")
    for bar, v in zip(bars, times, strict=False):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 5,
            f"{v:.0f} ms",
            ha="center",
            fontsize=10,
        )
    plt.tight_layout()
    plt.savefig(reports_dir / "inference_time.png", dpi=150)
    plt.close()
    print("  Zapisano: inference_time.png")

    # Wykres 3: VRAM
    _, ax = plt.subplots(figsize=(8, 5))
    vrams = [
        metrics["traditional"]["avg_vram_peak_mb"],
        metrics["multimodal"]["avg_vram_peak_mb"],
    ]
    bars = ax.bar(pipe_labels, vrams, color=colors, width=0.5)
    ax.set_ylabel("Srednie VRAM (MB)")
    ax.set_title("Srednie zuzycie VRAM")
    for bar, v in zip(bars, vrams, strict=False):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 5,
            f"{v:.0f} MB",
            ha="center",
            fontsize=10,
        )
    plt.tight_layout()
    plt.savefig(reports_dir / "vram_comparison.png", dpi=150)
    plt.close()
    print("  Zapisano: vram_comparison.png")

    # Wykres 4: Per-make accuracy
    all_makes = sorted(
        set(
            list(metrics["traditional"]["per_make"].keys())
            + list(metrics["multimodal"]["per_make"].keys())
        )
    )
    if all_makes:
        _, ax = plt.subplots(figsize=(14, 6))
        x = np.arange(len(all_makes))
        width = 0.35
        trad_accs = [metrics["traditional"]["per_make"].get(m, 0) * 100 for m in all_makes]
        multi_accs = [metrics["multimodal"]["per_make"].get(m, 0) * 100 for m in all_makes]
        ax.bar(x - width / 2, trad_accs, width, label="Tradycyjny", color=colors[0])
        ax.bar(x + width / 2, multi_accs, width, label="Multimodalny", color=colors[1])
        ax.set_xticks(x)
        ax.set_xticklabels(all_makes, rotation=45, ha="right", fontsize=8)
        ax.set_ylabel("Accuracy (%)")
        ax.set_title("Accuracy per marka")
        ax.legend()
        ax.set_ylim(0, 105)
        plt.tight_layout()
        plt.savefig(reports_dir / "per_make_accuracy.png", dpi=150)
        plt.close()
        print("  Zapisano: per_make_accuracy.png")

    print("  Wszystkie wykresy wygenerowane.")


def save_results(results: dict, metrics: dict, reports_dir: Path):
    """Zapisz szczegolowe wyniki do CSV i JSON."""
    csv_path = reports_dir / "results.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "filename",
                "true_make",
                "true_model",
                "trad_make",
                "trad_model",
                "trad_conf",
                "trad_time_ms",
                "trad_vram_mb",
                "multi_make",
                "multi_model",
                "multi_conf",
                "multi_time_ms",
                "multi_vram_mb",
            ]
        )
        for row in load_ground_truth(CSV_PATH):
            fname = row["filename"]
            trad = results.get(fname, {}).get("traditional") or {}
            multi = results.get(fname, {}).get("multimodal") or {}
            writer.writerow(
                [
                    fname,
                    row["make"],
                    row["model"],
                    trad.get("make", ""),
                    trad.get("model", ""),
                    trad.get("confidence", ""),
                    trad.get("inference_time_ms", ""),
                    trad.get("vram_peak_mb", ""),
                    multi.get("make", ""),
                    multi.get("model", ""),
                    multi.get("confidence", ""),
                    multi.get("inference_time_ms", ""),
                    multi.get("vram_peak_mb", ""),
                ]
            )
    print(f"  Zapisano: {csv_path}")

    json_path = reports_dir / "summary.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(f"  Zapisano: {json_path}")


def main():
    run_name = datetime.now().strftime("%Y%m%d_%H%M%S")
    reports_dir = REPORTS_BASE_DIR / run_name
    reports_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("  BATCH TEST - Car Vision VLM")
    print("=" * 60)
    print()

    ground_truth = load_ground_truth(CSV_PATH)
    print(f"  Zdjecia: {len(ground_truth)}")
    print(f"  Backend: {BACKEND_URL}")
    print()

    try:
        r = httpx.get(f"{BACKEND_URL}/health", timeout=5)
        print(f"  Backend: OK {r.json()}")
    except Exception as e:
        print(f"  Backend: ERROR {e}")
        print("  Uruchom: docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d")
        sys.exit(1)
    print()

    all_results = {}
    for i, row in enumerate(ground_truth):
        filename = row["filename"]
        print(f"  [{i + 1}/{len(ground_truth)}] {filename} ...", end=" ")
        result = predict_image(filename)
        if result:
            all_results[filename] = result
            trad = result.get("traditional") or {}
            multi = result.get("multimodal") or {}
            print(
                f"trad={trad.get('make', '?')}/{trad.get('model', '?')}  "
                f"multi={multi.get('make', '?')}/{multi.get('model', '?')}"
            )
        else:
            print("ERROR")

    print()
    print(f"  Przetworzono: {len(all_results)}/{len(ground_truth)} zdjec")
    print()

    metrics = evaluate(ground_truth, all_results)

    for pipe in ["traditional", "multimodal"]:
        m = metrics[pipe]
        print(f"  {pipe}:")
        print(f"     Zdjecia: {m['total_images']}")
        print(f"     Accuracy (marka):       {m['make_accuracy'] * 100:.1f}%")
        print(f"     Accuracy (marka+model): {m['full_accuracy'] * 100:.1f}%")
        print(f"     Sredni czas:            {m['avg_inference_time_ms']:.0f} ms")
        print(f"     Srednie VRAM:           {m['avg_vram_peak_mb']:.0f} MB")
        print()

    print("  Generowanie wykresow...")
    generate_charts(metrics, reports_dir)

    print("  Zapis wynikow...")
    save_results(all_results, metrics, reports_dir)

    print()
    print("=" * 60)
    print("  Batch test zakonczony.")
    print(f"  Wyniki w: {reports_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
