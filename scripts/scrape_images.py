import argparse
import csv
import random
import sys
import time
from pathlib import Path

import httpx
import torch
from PIL import Image

try:
    from ddgs import DDGS

    DDG_AVAILABLE = True
except ImportError:
    DDG_AVAILABLE = False

try:
    import open_clip

    OPEN_CLIP_AVAILABLE = True
except ImportError:
    OPEN_CLIP_AVAILABLE = False

try:
    import imagehash

    IMAGEHASH_AVAILABLE = True
except ImportError:
    IMAGEHASH_AVAILABLE = False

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

N_CLASSES = len(CARS)

CLIP_MODEL_NAME = "ViT-B-32"
CLIP_PRETRAINED = "laion2b_s34b_b79k"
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


# ---------------------------------------------------------------------------
# Phase 1: DuckDuckGo download
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Phase 2: CLIP validation
# ---------------------------------------------------------------------------


def validate_clip(images_dir: Path, keep_per_class: int = 75, device: str = "cuda"):
    if not OPEN_CLIP_AVAILABLE:
        print("WARNING: open_clip_torch not installed. Skipping CLIP validation.")
        return

    print(f"Phase 2/4: CLIP validation (keep top {keep_per_class}/class)")

    clip_model, _, preprocess = open_clip.create_model_and_transforms(
        CLIP_MODEL_NAME, pretrained=CLIP_PRETRAINED
    )
    clip_model = clip_model.to(device).eval()
    tokenizer = open_clip.get_tokenizer(CLIP_MODEL_NAME)

    for idx, (make, car_model) in enumerate(CARS):
        class_dir = images_dir / slug(make, car_model)
        if not class_dir.exists():
            continue
        images = sorted(class_dir.glob("*.jpg"))
        if len(images) <= keep_per_class:
            if idx < 3:
                print(
                    f"  [{idx + 1:2d}/{N_CLASSES}] {make} {car_model:12s} ... {len(images)} imgs (skip)"
                )
            continue

        text_prompts = [
            f"a photo of a {make} {car_model} car, exterior view",
            f"a {make} {car_model} vehicle on the street",
            f"{make} {car_model} car",
        ]
        text_tokens = tokenizer(text_prompts).to(device)

        scores: list[tuple[float, Path]] = []

        for start in range(0, len(images), CLIP_BATCH_SIZE):
            batch_paths = images[start : start + CLIP_BATCH_SIZE]
            batch_imgs = []
            for p in batch_paths:
                try:
                    img = Image.open(p).convert("RGB")
                    batch_imgs.append(preprocess(img))
                except Exception:
                    batch_imgs.append(torch.zeros(3, 224, 224))

            if not batch_imgs:
                continue
            img_tensor = torch.stack(batch_imgs).to(device)

            with torch.no_grad():
                img_feat = clip_model.encode_image(img_tensor)
                text_feat = clip_model.encode_text(text_tokens)
                img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)
                text_feat = text_feat / text_feat.norm(dim=-1, keepdim=True)
                sim = (img_feat @ text_feat.T).mean(dim=1)
                for j, s in enumerate(sim.cpu().tolist()):
                    scores.append((s, batch_paths[j]))

        scores.sort(key=lambda x: x[0], reverse=True)

        removed = 0
        for _, p in scores[keep_per_class:]:
            _safe_unlink(p)
            removed += 1

        if idx < 10 or removed > 0:
            print(
                f"  [{idx + 1:2d}/{N_CLASSES}] {make} {car_model:12s} ... kept {keep_per_class}, removed {removed}"
            )

    total = sum(
        len(list((images_dir / slug(m, c)).glob("*.jpg")))
        for m, c in CARS
        if (images_dir / slug(m, c)).exists()
    )
    print(f"After CLIP: {total} total images\n")


# ---------------------------------------------------------------------------
# Phase 3: Quality + dedup
# ---------------------------------------------------------------------------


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


def _deduplicate_directory(dir_path: Path, threshold: int = 5):
    if not IMAGEHASH_AVAILABLE:
        return
    hashes: dict = {}
    for img_path in sorted(dir_path.glob("*")):
        if img_path.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp"):
            continue
        try:
            h = imagehash.phash(Image.open(img_path))
            for existing_h in list(hashes.keys()):
                if h - existing_h < threshold:
                    _safe_unlink(img_path)
                    break
            else:
                hashes[h] = img_path
        except Exception:
            _safe_unlink(img_path)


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
        _deduplicate_directory(class_dir)
        _rename_sequential(class_dir)
        after = len(list(class_dir.glob("*.jpg")))
        if before != after:
            print(f"  {make} {model}: {before} -> {after} ({before - after} removed)")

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


# ---------------------------------------------------------------------------
# Phase 4: CSVs
# ---------------------------------------------------------------------------


def generate_csvs(
    images_dir: Path,
    output_dir: Path,
    val_split: float = 0.1,
    test_split: float = 0.2,
    seed: int = 42,
):
    print("Phase 4/4: Generating train.csv / val.csv / test.csv")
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
            test_rows.append((str(img), make, model, label_id))
        for img in images[n_test : n_test + n_val]:
            val_rows.append((str(img), make, model, label_id))
        for img in images[n_test + n_val :]:
            train_rows.append((str(img), make, model, label_id))

    output_dir.mkdir(parents=True, exist_ok=True)

    for name, rows in [("train.csv", train_rows), ("val.csv", val_rows), ("test.csv", test_rows)]:
        csv_path = output_dir / name
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["filename", "make", "model", "label_id"])
            writer.writerows(rows)
        print(f"  Saved: {csv_path} ({len(rows)} rows)")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description="DDG + CLIP car image dataset builder")
    parser.add_argument("--output", default="dataset", help="Output directory")
    parser.add_argument("--raw-per-class", type=int, default=120)
    parser.add_argument("--keep-per-class", type=int, default=75)
    parser.add_argument("--delay", type=float, default=1.5)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--skip-ddg", action="store_true", help="Skip DDG download")
    parser.add_argument("--skip-clip", action="store_true", help="Skip CLIP validation")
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
        validate_clip(images_dir, keep_per_class=args.keep_per_class, device=args.device)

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
