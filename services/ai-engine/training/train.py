import argparse
import hashlib
import json
import random
import time
from datetime import UTC, datetime

import numpy as np
import timm
import torch
from config import (
    ACCUMULATION_STEPS,
    AUTO_AUGMENT,
    BACKBONE_LR_FACTOR,
    BATCH_SIZE,
    BEST_WEIGHTS,
    CARS,
    DROP_PATH_RATE,
    EARLY_STOPPING_PATIENCE,
    LABEL_SMOOTHING,
    LEARNING_RATE,
    LR_FACTOR,
    LR_PATIENCE,
    MODEL_NAME,
    NUM_CLASSES,
    NUM_EPOCHS,
    NUM_WORKERS,
    RANDOM_ERASING_PROB,
    SEED,
    TRAIN_CSV,
    VAL_CSV,
    WARMUP_EPOCHS,
    WEIGHT_DECAY,
)
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import CarDataset


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_one_epoch(model, loader, criterion, optimizer, scaler, device, epoch, total_epochs):  # noqa: PLR0913
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    use_amp = device.type == "cuda"
    pbar = tqdm(loader, desc=f"Train [{epoch}/{total_epochs}]")
    optimizer.zero_grad()

    for step, (imgs, lbls) in enumerate(pbar):
        imgs, lbls = imgs.to(device), lbls.to(device)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            logits = model(imgs)
            loss = criterion(logits, lbls) / ACCUMULATION_STEPS
        scaler.scale(loss).backward()

        if (step + 1) % ACCUMULATION_STEPS == 0 or (step + 1) == len(loader):
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

        running_loss += loss.item() * ACCUMULATION_STEPS * imgs.size(0)
        correct += logits.argmax(1).eq(lbls).sum().item()
        total += lbls.size(0)
        pbar.set_postfix({"loss": f"{running_loss / total:.3f}", "acc": f"{correct / total:.3f}"})

    return running_loss / total, correct / total


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0
    for imgs, lbls in tqdm(loader, desc="Validating"):
        imgs, lbls = imgs.to(device), lbls.to(device)
        logits = model(imgs)
        running_loss += criterion(logits, lbls).item() * imgs.size(0)
        correct += logits.argmax(1).eq(lbls).sum().item()
        total += lbls.size(0)
    return running_loss / total, correct / total


def main():
    parser = argparse.ArgumentParser(description="Fine-tune EfficientNetV2 na zbiorze samochodów")
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--auto-augment", default=AUTO_AUGMENT, help="konfiguracja timm RandAugment"
    )
    parser.add_argument("--backbone-lr-factor", type=float, default=BACKBONE_LR_FACTOR)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--no-crops",
        action="store_true",
        help="trenuj na pełnych zdjęciach (UWAGA: inferencja używa cropów YOLO - zostaw cropy włączone)",
    )
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device(args.device)
    use_crops = not args.no_crops
    print(f"Device: {device} | klas: {NUM_CLASSES} | crops: {use_crops}\n")

    started_at = datetime.now(UTC).isoformat()
    start_time = time.perf_counter()

    model = timm.create_model(
        MODEL_NAME, pretrained=True, num_classes=NUM_CLASSES, drop_path_rate=DROP_PATH_RATE
    )
    model = model.to(device)

    # Preprocessing z konfiguracji modelu - identyczny w treningu i inferencji (mean/std, rozmiar)
    data_cfg = timm.data.resolve_model_data_config(model)
    train_tf = timm.data.create_transform(
        **data_cfg, is_training=True, auto_augment=args.auto_augment, re_prob=RANDOM_ERASING_PROB
    )
    val_tf = timm.data.create_transform(**data_cfg, is_training=False)
    print(f"Konfiguracja danych modelu: {data_cfg}")

    train_set = CarDataset(TRAIN_CSV, train_tf, use_crops)
    val_set = CarDataset(VAL_CSV, val_tf, use_crops)
    print(f"Train: {len(train_set)} | Val: {len(val_set)}")

    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        generator=generator,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=args.batch_size * 2,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )

    # Rozgrzewka: tylko klasyfikator, potem odmrożenie całej sieci
    head_ids = {id(p) for p in model.get_classifier().parameters()}
    for param in model.parameters():
        param.requires_grad = id(param) in head_ids

    def make_optim(params, lr):
        optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=WEIGHT_DECAY)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=LR_FACTOR, patience=LR_PATIENCE
        )
        return optimizer, scheduler

    optimizer, scheduler = make_optim(
        filter(lambda p: p.requires_grad, model.parameters()), args.lr
    )
    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    best_val_acc, best_epoch, patience_counter = 0.0, 0, 0
    history: list[dict] = []

    for epoch in range(1, args.epochs + 1):
        if epoch == WARMUP_EPOCHS + 1:
            print(f"\n--- Odmrażanie backbone'u w epoce {epoch} ---")
            for param in model.parameters():
                param.requires_grad = True
            optimizer, scheduler = make_optim(model.parameters(), args.lr * args.backbone_lr_factor)

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device, epoch, args.epochs
        )
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        scheduler.step(val_acc)

        print(
            f"Epoch {epoch:2d}/{args.epochs} | train loss {train_loss:.4f} acc {train_acc:.4f} | "
            f"val loss {val_loss:.4f} acc {val_acc:.4f} | LR {optimizer.param_groups[0]['lr']:.2e}"
        )
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "train_acc": round(train_acc, 4),
                "val_loss": round(val_loss, 4),
                "val_acc": round(val_acc, 4),
                "lr": optimizer.param_groups[0]["lr"],
            }
        )

        if val_acc > best_val_acc:
            best_val_acc, best_epoch, patience_counter = val_acc, epoch, 0
            BEST_WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), BEST_WEIGHTS)
            print(f"  -> zapisano najlepszy model (val_acc={val_acc:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= EARLY_STOPPING_PATIENCE:
                print(f"Early stopping po {epoch} epokach")
                break

    class_map = {str(i): [make, model_name] for i, (make, model_name) in enumerate(CARS)}
    (BEST_WEIGHTS.parent / "class_map.json").write_text(
        json.dumps(class_map, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    total_elapsed = time.perf_counter() - start_time
    meta = {
        "model": MODEL_NAME,
        "num_classes": NUM_CLASSES,
        "classes_sha1": hashlib.sha1(json.dumps(class_map, sort_keys=True).encode()).hexdigest(),
        "device": str(device),
        "seed": args.seed,
        "use_crops": use_crops,
        "data_config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in data_cfg.items()},
        "train_samples": len(train_set),
        "val_samples": len(val_set),
        "args": vars(args),
        "epochs_requested": args.epochs,
        "epochs_run": len(history),
        "best_epoch": best_epoch,
        "best_val_acc": round(best_val_acc, 4),
        "started_at": started_at,
        "finished_at": datetime.now(UTC).isoformat(),
        "total_time_seconds": round(total_elapsed, 2),
    }
    (BEST_WEIGHTS.parent / "history.json").write_text(
        json.dumps({"meta": meta, "history": history}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(
        f"\nTrening zakończony. Najlepsza val acc: {best_val_acc:.4f} (epoka {best_epoch}), {total_elapsed / 60:.1f} min"
    )
    print(f"Wagi: {BEST_WEIGHTS}")


if __name__ == "__main__":
    main()
