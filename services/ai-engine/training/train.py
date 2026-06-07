import argparse
import json

import timm
import torch
from config import (
    ACCUMULATION_STEPS,
    BATCH_SIZE,
    BEST_WEIGHTS,
    CARS,
    EARLY_STOPPING_PATIENCE,
    IMAGE_SIZE,
    IMAGES_DIR,
    LEARNING_RATE,
    LR_FACTOR,
    LR_PATIENCE,
    MODEL_NAME,
    NUM_CLASSES,
    NUM_EPOCHS,
    NUM_WORKERS,
    TRAIN_CSV,
    VAL_CSV,
    WARMUP_EPOCHS,
    WEIGHT_DECAY,
)
from dataset import CarDataset
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm


def train_one_epoch(model, loader, criterion, optimizer, scaler, device, epoch, total_epochs):  # noqa: PLR0913
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(loader, desc=f"Train [{epoch}/{total_epochs}]")
    optimizer.zero_grad()

    for step, (imgs, lbls) in enumerate(pbar):
        imgs = imgs.to(device)
        lbls = lbls.to(device)

        with torch.amp.autocast("cuda"):
            logits = model(imgs)
            loss = criterion(logits, lbls) / ACCUMULATION_STEPS

        scaler.scale(loss).backward()

        if (step + 1) % ACCUMULATION_STEPS == 0 or (step + 1) == len(loader):
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

        running_loss += loss.item() * ACCUMULATION_STEPS * imgs.size(0)
        _, preds = logits.max(1)
        correct += preds.eq(lbls).sum().item()
        total += lbls.size(0)

        pbar.set_postfix(
            {
                "loss": f"{running_loss / total:.3f}",
                "acc": f"{correct / total:.3f}",
            }
        )

    return running_loss / total, correct / total


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for imgs, lbls in tqdm(loader, desc="Validating"):
        imgs = imgs.to(device)
        lbls = lbls.to(device)

        logits = model(imgs)
        loss = criterion(logits, lbls)

        running_loss += loss.item() * imgs.size(0)
        _, preds = logits.max(1)
        correct += preds.eq(lbls).sum().item()
        total += lbls.size(0)

    return running_loss / total, correct / total


def main():
    parser = argparse.ArgumentParser(description="Fine-tune EfficientNet on car dataset")
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    print(f"Device: {device}")
    print(f"Classes: {NUM_CLASSES}")
    print()

    # Dataset
    train_set = CarDataset(TRAIN_CSV, IMAGES_DIR, image_size=IMAGE_SIZE, is_train=True)
    val_set = CarDataset(VAL_CSV, IMAGES_DIR, image_size=IMAGE_SIZE, is_train=False)
    print(f"Train samples: {len(train_set)}")
    print(f"Val samples: {len(val_set)}")

    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=args.batch_size * 2,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )

    # Model
    model = timm.create_model(MODEL_NAME, pretrained=True, num_classes=NUM_CLASSES)
    model = model.to(device)

    # Freeze backbone for warmup
    for name, param in model.named_parameters():
        if "classifier" not in name and "head" not in name and "fc" not in name:
            param.requires_grad = False

    # Optimizer & scheduler
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr,
        weight_decay=WEIGHT_DECAY,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=LR_FACTOR,
        patience=LR_PATIENCE,
    )
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda")

    best_val_acc = 0.0
    patience_counter = 0

    for epoch in range(1, args.epochs + 1):
        if epoch == WARMUP_EPOCHS + 1:
            print(f"\n--- Unfreezing backbone at epoch {epoch} ---")
            for param in model.parameters():
                param.requires_grad = True
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=args.lr * 0.1, weight_decay=WEIGHT_DECAY
            )
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode="max",
                factor=LR_FACTOR,
                patience=LR_PATIENCE,
            )

        train_loss, train_acc = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            scaler,
            device,
            epoch,
            args.epochs,
        )
        val_loss, val_acc = validate(model, val_loader, criterion, device)

        scheduler.step(val_acc)

        print(
            f"Epoch {epoch:2d}/{args.epochs} | "
            f"Train loss: {train_loss:.4f}, acc: {train_acc:.4f} | "
            f"Val loss: {val_loss:.4f}, acc: {val_acc:.4f} | "
            f"LR: {optimizer.param_groups[0]['lr']:.2e}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            BEST_WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), BEST_WEIGHTS)
            print(f"  -> Saved best model (val_acc={val_acc:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= EARLY_STOPPING_PATIENCE:
                print(f"Early stopping after {epoch} epochs")
                break

    # Save class map alongside weights
    class_map_path = BEST_WEIGHTS.parent / "class_map.json"
    class_map = {str(i): [make, model] for i, (make, model) in enumerate(CARS)}
    with open(class_map_path, "w") as f:
        json.dump(class_map, f, indent=2, ensure_ascii=False)
    print(f"\nClass map saved: {class_map_path}")

    print(f"\nTraining complete. Best val accuracy: {best_val_acc:.4f}")
    print(f"Weights saved: {BEST_WEIGHTS}")


if __name__ == "__main__":
    main()
