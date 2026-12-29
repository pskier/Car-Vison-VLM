import argparse
import csv
import importlib.util
import json
import random
import sys
import time
from pathlib import Path

import httpx
import numpy as np
import torch
from PIL import Image

try:
    from ddgs import DDGS

    DDG_AVAILABLE = True
except ImportError:
    DDG_AVAILABLE = False

OPEN_CLIP_AVAILABLE = importlib.util.find_spec("open_clip") is not None

ROOT = Path(__file__).resolve().parents[1]
CLASSES_JSON = ROOT / "services" / "ai-engine" / "src" / "classes.json"
# Jedno źródło prawdy o klasach (kolejność = label_id): services/ai-engine/src/classes.json
CARS = [
    (c["make"], c["model"]) for c in json.loads(CLASSES_JSON.read_text(encoding="utf-8"))["classes"]
]

N_CLASSES = len(CARS)

CLIP_BATCH_SIZE = 64


def slug(make: str, model: str) -> str:
    s = f"{make.lower()}_{model.lower()}"
    s = s.replace(" ", "_").replace("-", "_")
    return s


def _safe_unlink(path: Path, retries: int = 3, delay: float = 0.5):
    for attempt in range(retries):
        try:
            path.unlink()
            return
        except PermissionError:
            if attempt < retries - 1:
                time.sleep(delay)
        except FileNotFoundError:
            return


def _safe_rename(src: Path, dst: Path, retries: int = 3, delay: float = 0.5):
    for attempt in range(retries):
        try:
            src.rename(dst)
            return
        except PermissionError:
            if attempt < retries - 1:
                time.sleep(delay)
        except FileNotFoundError:
            return


# Faza 1: pobieranie zdjęć (DuckDuckGo)


def _download_image(url: str, dest: Path, client: httpx.Client) -> bool:
    try:
        resp = client.get(url, timeout=10, follow_redirects=True)
        if resp.status_code == 200 and len(resp.content) > 2048:
            dest.write_bytes(resp.content)
            return True
    except Exception:
        pass
    return False


def _ddg_search(query: str, max_results: int, max_retries: int = 4) -> list[str]:
    for attempt in range(max_retries):
        try:
            results = list(DDGS().images(query, max_results=max_results))
            urls = [r["image"] for r in results if r.get("image")]
            if urls:
                return urls
        except Exception as e:
            err = str(e)[:120]
            if "403" in err or "Ratelimit" in err:
                wait = (2**attempt) * 2 + random.uniform(0, 2)
                if attempt < max_retries - 1:
                    time.sleep(wait)
                    continue
            if attempt < max_retries - 1:
                time.sleep(3)
                continue
    return []


def download_ddg(
    images_dir: Path,
    raw_per_class: int = 80,
    delay: float = 2.0,
):
    if not DDG_AVAILABLE:
        print("ERROR: ddgs not installed. pip install ddgs")
        sys.exit(1)

    print(f"Phase 1/4: DuckDuckGo download ({raw_per_class} raw/class)")
    print(f"Target: {N_CLASSES * raw_per_class} raw images across {N_CLASSES} classes\n")

    client = httpx.Client(
        headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"},
        timeout=httpx.Timeout(15.0, connect=10.0),
        limits=httpx.Limits(max_keepalive_connections=2, max_connections=10),
    )

    for idx, (make, model) in enumerate(CARS):
        class_dir = images_dir / slug(make, model)
        class_dir.mkdir(parents=True, exist_ok=True)
        existing = len(list(class_dir.glob("*.jpg")))
        if existing >= raw_per_class:
            print(f"  [{idx + 1:2d}/{N_CLASSES}] {make} {model:12s} ... {existing} already (skip)")
            time.sleep(delay * 0.2)
            continue

        queries = [
            f"{make} {model} car exterior front view",
            f"{make} {model} car exterior side view",
            f"{make} {model} car exterior rear view",
            f"{make} {model} car exterior",
        ]

        total = existing
        for query in queries:
            if total >= raw_per_class:
                break
            image_urls = _ddg_search(query, max_results=raw_per_class + 20)
            for url in image_urls:
                if total >= raw_per_class:
                    break
                dest = class_dir / f"{total:04d}.jpg"
                if _download_image(url, dest, client):
                    total += 1
            time.sleep(delay * random.uniform(0.7, 1.3))

        print(
            f"  [{idx + 1:2d}/{N_CLASSES}] {make} {model:12s} ... "
            f"{total - existing} new ({total} total)"
        )
        time.sleep(delay * random.uniform(0.7, 1.3))

    client.close()

    total = sum(
        len(list((images_dir / slug(m, c)).glob("*.jpg")))
        for m, c in CARS
        if (images_dir / slug(m, c)).exists()
    )
    print(f"\nDownloaded: {total} total raw images\n")


# Faza 2: weryfikacja etykiet (CLIP)


def validate_clip(
    images_dir: Path,
    keep_per_class: int = 75,
    device: str = "cuda",
    top_k: int = 2,
    min_prob: float = 0.20,
):
    """Konkurencyjna weryfikacja: zdjęcie zostaje, tylko jeśli CLIP, porównując je ze wszystkimi
    klasami, umieszcza jego etykietę w top-k z prawdopodobieństwem >= min_prob i jest to ujęcie
    zewnętrzne. Poprzednia wersja porównywała zdjęcie tylko z opisem własnej klasy, więc nie
    wykrywała zdjęć innych modeli (np. Octavia vs Superb)."""
    try:
        from clip_verify import ClipVerifier, is_exterior, label_rank
    except ImportError:
        print("WARNING: open_clip_torch / clip_verify niedostępne. Pomijam weryfikację CLIP.")
        return
    if not OPEN_CLIP_AVAILABLE:
        print("WARNING: open_clip_torch not installed. Skipping CLIP validation.")
        return

    print(
        f"Phase 2/4: competitive CLIP verification (top-{top_k}, p>={min_prob}, keep {keep_per_class}/class)"
    )
    verifier = ClipVerifier(device=device)
    slugs = [slug(m, c) for m, c in verifier.classes]
    stats = {"kept": 0, "wrong_class": 0, "non_exterior": 0, "over_limit": 0}

    for idx, (make, car_model) in enumerate(CARS):
        class_dir = images_dir / slugs[idx]
        images = sorted(class_dir.glob("*.jpg")) if class_dir.exists() else []
        if not images:
            continue
        emb, ok = verifier.encode_images(images, batch_size=CLIP_BATCH_SIZE)
        probs = verifier.class_probs(emb)
        labels = np.full(len(images), idx)
        rank = label_rank(probs, labels)
        p_label = probs[:, idx]
        exterior = is_exterior(verifier.view_probs(emb), verifier.view_names)

        good = ok & (rank < top_k) & (p_label >= min_prob) & exterior
        order = sorted((i for i in range(len(images)) if good[i]), key=lambda i: -p_label[i])
        keep = set(order[:keep_per_class])
        removed_wrong = removed_view = removed_limit = 0
        for i, path in enumerate(images):
            if i in keep:
                continue
            if not exterior[i]:
                removed_view += 1
            elif not good[i]:
                removed_wrong += 1
            else:
                removed_limit += 1
            _safe_unlink(path)
        stats["kept"] += len(keep)
        stats["wrong_class"] += removed_wrong
        stats["non_exterior"] += removed_view
        stats["over_limit"] += removed_limit
        print(
            f"  [{idx + 1:2d}/{N_CLASSES}] {make} {car_model:12s} ... kept {len(keep)} / {len(images)} "
            f"(inna klasa {removed_wrong}, nie-zewnętrzne {removed_view}, nadmiar {removed_limit})"
        )
        if len(keep) < keep_per_class * 0.5:
            print("      UWAGA: mało zdjęć po weryfikacji - zwiększ --raw-per-class dla tej klasy")

    print(f"After CLIP: {stats}\n")


# Faza 3: jakość i deduplikacja


def _filter_quality(dir_path: Path, min_size: int = 300, min_kb: int = 5):
    for img_path in list(dir_path.glob("*")):
        if img_path.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp"):
            continue
        try:
            if img_path.stat().st_size < min_kb * 1024:
                _safe_unlink(img_path)
                continue
            img = Image.open(img_path)
            w, h = img.size
            if w < min_size or h < min_size:
                _safe_unlink(img_path)
                continue
            if max(w, h) / min(w, h) > 4:
                _safe_unlink(img_path)
                continue
        except Exception:
            _safe_unlink(img_path)


def _deduplicate_global(images_dir: Path):
    """Duplikaty w całym zbiorze (nie tylko w obrębie klasy), z weryfikacją pikseli.

    Sam pHash daje kolizje na zdjęciach studyjnych (różne auta, białe tło), więc kandydatów z hashy
    potwierdzamy porównaniem pikseli. Kopie w jednej klasie: zostaje pierwsza. Ten sam obraz
    w kilku klasach: etykieta jest niepewna, więc usuwamy wszystkie kopie."""
    from dataset_tools import (
        class_of,
        clusters,
        compute_hashes,
        duplicate_pairs,
        is_true_duplicate,
        list_images,
        pixel_similarity,
    )

    paths = list_images(images_dir)
    if len(paths) < 2:
        return
    h = compute_hashes(paths)
    verified = []
    for i, j, dp, dd in duplicate_pairs(h["phash"], h["dhash"], 8, 14):
        mad, corr = pixel_similarity(paths[i], paths[j])
        if is_true_duplicate(mad, corr):
            verified.append((i, j, dp, dd))
    removed_same = removed_conflict = 0
    for members in clusters(len(paths), verified).values():
        classes = {class_of(paths[m]) for m in members}
        if len(classes) > 1:
            for m in members:
                _safe_unlink(paths[m])
                removed_conflict += 1
        else:
            for m in members[1:]:
                _safe_unlink(paths[m])
                removed_same += 1
    print(
        f"  Duplikaty: usunięto {removed_same} kopii w klasie, {removed_conflict} zdjęć z konfliktem klas"
    )


def _rename_sequential(dir_path: Path):
    images = sorted(
        [p for p in dir_path.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")]
    )
    for i, path in enumerate(images):
        new_name = dir_path / f"{i:04d}.jpg"
        if path != new_name:
            tmp = dir_path / f"_tmp_{i:04d}.jpg"
            _safe_rename(path, tmp)
    for p in dir_path.glob("_tmp_*.jpg"):
        final = dir_path / p.name.replace("_tmp_", "")
        _safe_rename(p, final)


def postprocess(images_dir: Path):
    print("Phase 3/4: Quality filter + dedup + rename")
    for make, model in CARS:
        class_dir = images_dir / slug(make, model)
        if not class_dir.exists():
            continue
        before = len(list(class_dir.glob("*")))
        _filter_quality(class_dir)
        after = len(list(class_dir.glob("*")))
        if before != after:
            print(f"  {make} {model}: {before} -> {after} ({before - after} usunięto: jakość)")
    _deduplicate_global(images_dir)
    for make, model in CARS:
        class_dir = images_dir / slug(make, model)
        if class_dir.exists():
            _rename_sequential(class_dir)

    total = 0
    missing = []
    for make, model in CARS:
        class_dir = images_dir / slug(make, model)
        count = len(list(class_dir.glob("*.jpg"))) if class_dir.exists() else 0
        total += count
        if count == 0:
            missing.append(f"{make} {model}")
    print(f"After postprocess: {total} images")
    if missing:
        print(f"WARNING - 0 images for: {', '.join(missing)}")
    print()


# Faza 4: pliki CSV


def _rel(path: Path) -> str:
    """Ścieżka względem korzenia repo (przenośna między komputerami i Dockerem)."""
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def generate_csvs(
    images_dir: Path,
    output_dir: Path,
    val_split: float = 0.1,
    test_split: float = 0.2,
    seed: int = 42,
):
    print("Phase 4/4: Generating train.csv / val.csv / test.csv")
    print(
        "  UWAGA: podział jest losowy per zdjęcie; po wygenerowaniu uruchom scripts/audit_dataset.py"
    )
    rng = random.Random(seed)
    train_rows = []
    val_rows = []
    test_rows = []

    for label_id, (make, model) in enumerate(CARS):
        class_dir = images_dir / slug(make, model)
        if not class_dir.exists():
            continue
        images = sorted(class_dir.glob("*.jpg"))
        if not images:
            continue
        rng.shuffle(images)
        n = len(images)
        n_test = max(1, int(n * test_split))
        n_val = max(1, int(n * val_split))
        if n_test + n_val >= n:
            n_test = max(0, n - 1)
            n_val = 0
        for img in images[:n_test]:
            test_rows.append((_rel(img), make, model, label_id))
        for img in images[n_test : n_test + n_val]:
            val_rows.append((_rel(img), make, model, label_id))
        for img in images[n_test + n_val :]:
            train_rows.append((_rel(img), make, model, label_id))

    output_dir.mkdir(parents=True, exist_ok=True)

    for name, rows in [("train.csv", train_rows), ("val.csv", val_rows), ("test.csv", test_rows)]:
        csv_path = output_dir / name
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["filename", "make", "model", "label_id"])
            writer.writerows(rows)
        print(f"  Saved: {csv_path} ({len(rows)} rows)")


# Uruchomienie


def main():
    parser = argparse.ArgumentParser(description="DDG + CLIP car image dataset builder")
    parser.add_argument("--output", default="dataset", help="Output directory")
    parser.add_argument("--raw-per-class", type=int, default=120)
    parser.add_argument("--keep-per-class", type=int, default=75)
    parser.add_argument("--delay", type=float, default=1.5)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--skip-ddg", action="store_true", help="Skip DDG download")
    parser.add_argument("--skip-clip", action="store_true", help="Skip CLIP validation")
    parser.add_argument("--clip-top-k", type=int, default=2, help="etykieta musi być w top-k CLIP")
    parser.add_argument("--clip-min-prob", type=float, default=0.20)
    parser.add_argument("--val-split", type=float, default=0.1)
    parser.add_argument("--test-split", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    base_dir = Path(args.output).resolve()
    images_dir = base_dir / "images"
    csv_dir = base_dir

    print("=" * 60)
    print("  Car Dataset Builder (DDG + CLIP)")
    print("=" * 60)
    print(f"  Classes:    {N_CLASSES}")
    print(f"  Raw/class:  {args.raw_per_class}")
    print(f"  Keep/class: {args.keep_per_class}")
    print(f"  Output:     {base_dir}")
    print(f"  Device:     {args.device}")
    print()

    if not args.skip_ddg:
        download_ddg(images_dir, raw_per_class=args.raw_per_class, delay=args.delay)

    if not args.skip_clip:
        validate_clip(
            images_dir,
            keep_per_class=args.keep_per_class,
            device=args.device,
            top_k=args.clip_top_k,
            min_prob=args.clip_min_prob,
        )

    postprocess(images_dir)
    generate_csvs(images_dir, csv_dir, args.val_split, args.test_split, args.seed)

    total = sum(
        len(list((images_dir / slug(m, c)).glob("*.jpg")))
        for m, c in CARS
        if (images_dir / slug(m, c)).exists()
    )
    print(f"\nFinal dataset: {total} images across {N_CLASSES} classes")
    print("Done.")


if __name__ == "__main__":
    main()
