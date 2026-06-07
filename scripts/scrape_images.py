import argparse
import csv
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

try:
    from bing_image_downloader import downloader as bing_dl

    BING_AVAILABLE = True
except ImportError:
    BING_AVAILABLE = False

try:
    import imagehash
    from PIL import Image

    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False

CARS = [
    ("Audi", "A3"),
    ("Audi", "A4"),
    ("Audi", "A5"),
    ("Audi", "A6"),
    ("Audi", "A8"),
    ("Audi", "Q5"),
    ("Audi", "Q7"),
    ("Audi", "TT"),
    ("BMW", "1 Series"),
    ("BMW", "3 Series"),
    ("BMW", "5 Series"),
    ("BMW", "7 Series"),
    ("BMW", "X3"),
    ("BMW", "X5"),
    ("BMW", "X6"),
    ("Mercedes-Benz", "C-Class"),
    ("Mercedes-Benz", "E-Class"),
    ("Mercedes-Benz", "S-Class"),
    ("Mercedes-Benz", "A-Class"),
    ("Mercedes-Benz", "GLC"),
    ("Mercedes-Benz", "GLE"),
    ("Volkswagen", "Golf"),
    ("Volkswagen", "Passat"),
    ("Volkswagen", "Polo"),
    ("Volkswagen", "Tiguan"),
    ("Volkswagen", "Touran"),
    ("Toyota", "Corolla"),
    ("Toyota", "Camry"),
    ("Toyota", "RAV4"),
    ("Toyota", "Yaris"),
    ("Toyota", "Avensis"),
    ("Ford", "Focus"),
    ("Ford", "Fiesta"),
    ("Ford", "Kuga"),
    ("Ford", "Mondeo"),
    ("Ford", "Mustang"),
    ("Opel", "Astra"),
    ("Opel", "Corsa"),
    ("Opel", "Insignia"),
    ("Opel", "Mokka"),
    ("Opel", "Zafira"),
    ("Renault", "Clio"),
    ("Renault", "Megane"),
    ("Renault", "Captur"),
    ("Renault", "Scenic"),
    ("Renault", "Talisman"),
    ("Skoda", "Octavia"),
    ("Skoda", "Superb"),
    ("Skoda", "Fabia"),
    ("Skoda", "Kodiaq"),
    ("Skoda", "Karoq"),
    ("Hyundai", "i30"),
    ("Hyundai", "Tucson"),
    ("Hyundai", "Santa Fe"),
    ("Hyundai", "Elantra"),
    ("Hyundai", "Kona"),
    ("Kia", "Ceed"),
    ("Kia", "Sportage"),
    ("Kia", "Sorento"),
    ("Kia", "Picanto"),
    ("Kia", "Stonic"),
    ("Peugeot", "208"),
    ("Peugeot", "308"),
    ("Peugeot", "3008"),
    ("Peugeot", "5008"),
    ("Peugeot", "508"),
]


def slug(make: str, model: str) -> str:
    s = f"{make.lower()}_{model.lower()}"
    s = s.replace(" ", "_").replace("-", "_")
    return s


def build_query(make: str, model: str) -> str:
    return f"{make} {model} car front side exterior -interior -rear -dashboard"


def _deduplicate_directory(dir_path: Path, threshold: int = 5):
    if not PIL_AVAILABLE:
        return
    hashes = {}
    for img_path in sorted(dir_path.glob("*")):
        if img_path.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp"):
            continue
        try:
            h = imagehash.phash(Image.open(img_path))
            for existing_h, _ in hashes.items():
                if h - existing_h < threshold:
                    img_path.unlink()
                    break
            else:
                hashes[h] = img_path
        except Exception:
            img_path.unlink()


def _filter_quality(dir_path: Path, min_size: int = 300, min_kb: int = 5):
    if not PIL_AVAILABLE:
        return
    for img_path in list(dir_path.glob("*")):
        if img_path.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp"):
            continue
        try:
            if img_path.stat().st_size < min_kb * 1024:
                img_path.unlink()
                continue
            img = Image.open(img_path)
            w, h = img.size
            if w < min_size or h < min_size:
                img_path.unlink()
                continue
            if max(w, h) / min(w, h) > 4:
                img_path.unlink()
                continue
        except Exception:
            img_path.unlink()


def _rename_sequential(dir_path: Path):
    images = sorted(
        [p for p in dir_path.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")]
    )
    for i, path in enumerate(images):
        new_name = dir_path / f"{i:04d}.jpg"
        if path != new_name:
            tmp = dir_path / f"_tmp_{i:04d}.jpg"
            path.rename(tmp)
    for p in dir_path.glob("_tmp_*.jpg"):
        final = dir_path / p.name.replace("_tmp_", "")
        p.rename(final)


def download_bing(dataset_dir: Path, max_per_class: int = 50, delay: float = 3.0, workers: int = 3):
    if not BING_AVAILABLE:
        print("ERROR: bing-image-downloader not installed.")
        print("  pip install bing-image-downloader imagehash Pillow")
        sys.exit(1)

    n_classes = len(CARS)
    print(f"Downloading from Bing ({max_per_class} img/class, {workers} workers)")
    print(f"Target: {n_classes} classes x ~{max_per_class} = ~{n_classes * max_per_class} images")

    def _download(info):
        idx, make, model = info
        class_slug = slug(make, model)
        class_dir = dataset_dir / class_slug
        class_dir.mkdir(parents=True, exist_ok=True)
        query = build_query(make, model)

        before_dirs = {p.name for p in dataset_dir.iterdir() if p.is_dir()}

        print(f"  [{idx + 1}/{n_classes}] {make} {model} ...", end=" ", flush=True)
        try:
            bing_dl.download(
                query,
                limit=max_per_class,
                output_dir=str(dataset_dir),
                adult_filter_off=False,
                force_replace=False,
                timeout=15,
            )
        except Exception as e:
            print(f"DOWNLOAD ERROR: {e}")
            return

        after_dirs = {p.name for p in dataset_dir.iterdir() if p.is_dir()}
        new_dirs = after_dirs - before_dirs - {class_slug}

        for new_dir_name in new_dirs:
            new_dir = dataset_dir / new_dir_name
            for img in new_dir.glob("*"):
                dst = class_dir / img.name
                if not dst.exists():
                    img.rename(dst)
            try:
                for leftover in new_dir.glob("*"):
                    leftover.unlink()
                new_dir.rmdir()
            except Exception:
                pass

        count = len(list(class_dir.glob("*")))
        print(f"{count} downloaded")
        time.sleep(delay * random.uniform(0.8, 1.2))

    infos = [(i, make, model) for i, (make, model) in enumerate(CARS)]
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(_download, info): info for info in infos}
        for future in as_completed(futures):
            future.result()


def postprocess(dataset_dir: Path):
    print("\nCleaning and deduplication...")
    for make, model in CARS:
        class_dir = dataset_dir / slug(make, model)
        if not class_dir.exists():
            continue
        before = len(list(class_dir.glob("*")))
        _filter_quality(class_dir)
        _deduplicate_directory(class_dir)
        _rename_sequential(class_dir)
        after = len(list(class_dir.glob("*.jpg")))
        if before != after:
            print(f"  {make} {model}: {before} -> {after} ({before - after} removed)")

    total = 0
    missing = []
    for make, model in CARS:
        class_dir = dataset_dir / slug(make, model)
        count = len(list(class_dir.glob("*.jpg"))) if class_dir.exists() else 0
        total += count
        if count == 0:
            missing.append(f"{make} {model}")
    print(f"\nTotal: {total} images after cleaning")
    if missing:
        print(f"WARNING - no images for: {', '.join(missing)}")


def generate_csvs(images_dir: Path, output_dir: Path, val_split: float = 0.2, seed: int = 42):
    rng = random.Random(seed)
    train_rows = []
    val_rows = []

    for label_id, (make, model) in enumerate(CARS):
        class_dir = images_dir / slug(make, model)
        if not class_dir.exists():
            continue
        images = sorted(class_dir.glob("*.jpg"))
        if not images:
            continue
        rng.shuffle(images)
        split_idx = max(1, int(len(images) * val_split))
        for img in images[:split_idx]:
            val_rows.append((str(img), make, model, label_id))
        for img in images[split_idx:]:
            train_rows.append((str(img), make, model, label_id))

    output_dir.mkdir(parents=True, exist_ok=True)

    for name, rows in [("train.csv", train_rows), ("val.csv", val_rows)]:
        csv_path = output_dir / name
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["filename", "make", "model", "label_id"])
            writer.writerows(rows)
        print(f"  Saved: {csv_path} ({len(rows)} rows)")


def main():
    parser = argparse.ArgumentParser(description="Download car images for fine-tuning")
    parser.add_argument("--output", default="dataset", help="Output directory")
    parser.add_argument("--max-per-class", type=int, default=50)
    parser.add_argument("--delay", type=float, default=3.0)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument(
        "--no-download", action="store_true", help="Skip download, only postprocess + CSV"
    )
    parser.add_argument("--val-split", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    base_dir = Path(args.output).resolve()
    images_dir = base_dir / "images"
    csv_dir = base_dir

    if not args.no_download:
        images_dir.mkdir(parents=True, exist_ok=True)
        download_bing(images_dir, args.max_per_class, args.delay, args.workers)

    print()
    postprocess(images_dir)
    print()
    generate_csvs(images_dir, csv_dir, args.val_split, args.seed)
    print("\nDone.")


if __name__ == "__main__":
    main()
