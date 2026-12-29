"""QLoRA: douczanie Qwen2.5-VL (4-bit) na zbiorze samochodów.

Użycie (z katalogu training/, wymaga GPU i zależności z services/ai-engine/requirements.txt):
    python train_vlm_lora.py --size 7b            # pełny trening
    python train_vlm_lora.py --check-data         # tylko kontrola danych i maskowania etykiet (bez modelu)

Wynik: weights/qwen2_5_vl_<size>_lora/ (adapter + history.json + training_meta.json).
Inferencja ładuje adapter automatycznie, a warianty zero-/few-shot wyłączają go (disable_adapter).
Ten sam QWEN_MAX_PIXELS musi obowiązywać w treningu i w ai-engine.
"""

import argparse
import json
import math
import random
import time
from datetime import UTC, datetime

import numpy as np
import torch
from config import SEED, TRAIN_CSV, VAL_CSV, WEIGHTS_DIR
from src.postprocessing.answer import interpret
from src.settings import get_settings
from tqdm import tqdm
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration
from vlm_data import VLMDataset, build_inputs

# Tylko warstwy liniowe części językowej (bez wieży wizyjnej "visual")
TARGET_REGEX = r"^(?!.*visual).*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(model, processor, process_vision_info, dataset, limit: int | None = None) -> float:
    from src.classes import canonicalize  # noqa: F401  (pewność, że classes.json się ładuje)

    model.eval()
    model.config.use_cache = True
    n = len(dataset) if not limit else min(limit, len(dataset))
    correct = 0
    for i in tqdm(range(n), desc="Walidacja (generacja)"):
        ex = dataset[i]
        inputs, _ = build_inputs(processor, process_vision_info, ex["image"])
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        out = model.generate(**inputs, max_new_tokens=32, do_sample=False)
        text = processor.tokenizer.decode(
            out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True
        )
        make, mdl = interpret(text)
        correct += int(make == ex["make"].lower() and mdl == ex["model"].lower())
    return correct / n


def main() -> None:
    s = get_settings()
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", default=s.qwen_size, choices=["3b", "7b"])
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--val-limit", type=int, default=0, help="0 = cały zbiór walidacyjny")
    ap.add_argument("--train-limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--check-data", action="store_true")
    args = ap.parse_args()

    set_seed(args.seed)
    model_id = f"Qwen/Qwen2.5-VL-{args.size.upper()}-Instruct"
    out_dir = WEIGHTS_DIR / f"qwen2_5_vl_{args.size}_lora"

    from qwen_vl_utils import process_vision_info

    processor = AutoProcessor.from_pretrained(
        model_id,
        min_pixels=s.qwen_min_pixels,
        max_pixels=s.qwen_max_pixels,
        revision=s.qwen_revision,
    )
    train_ds = VLMDataset(TRAIN_CSV, augment=True, limit=args.train_limit or None, seed=args.seed)
    val_ds = VLMDataset(VAL_CSV, augment=False)

    if args.check_data:
        for i in range(3):
            ex = train_ds[i]
            inputs, plen = build_inputs(
                processor, process_vision_info, ex["image"], ex["make"], ex["model"]
            )
            ids = inputs["input_ids"][0]
            target = processor.tokenizer.decode(ids[plen:])
            print(
                f"[{i}] tokenów: {ids.shape[0]}, prompt: {plen}, cel: {ids.shape[0] - plen} -> {target!r}"
            )
        print(f"Train: {len(train_ds)} | Val: {len(val_ds)} | max_pixels: {s.qwen_max_pixels}")
        return

    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    if not torch.cuda.is_available():
        raise SystemExit("Brak CUDA: trening LoRA wymaga GPU")
    props = torch.cuda.get_device_properties(0)
    print(
        f"GPU: {props.name}, {props.total_memory / 1024**3:.1f} GB (wolne: {torch.cuda.mem_get_info()[0] / 1024**3:.1f} GB)"
    )
    # Cały model na GPU 0. "auto" potrafi po cichu przerzucić warstwy na CPU, co spowalnia trening
    # kilkukrotnie; wolimy jawny błąd braku pamięci.
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id,
        quantization_config=quant,
        device_map={"": 0},
        torch_dtype=torch.bfloat16,
        revision=s.qwen_revision,
    )
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    model = get_peft_model(
        model,
        LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.05,
            target_modules=TARGET_REGEX,
            task_type="CAUSAL_LM",
        ),
    )
    model.print_trainable_parameters()

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    steps_per_epoch = math.ceil(len(train_ds) / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    warmup = max(1, int(0.05 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    history: list[dict] = []
    best_acc, best_epoch, bad = -1.0, 0, 0
    t_start = time.perf_counter()
    started = datetime.now(UTC).isoformat()

    for epoch in range(1, args.epochs + 1):
        model.train()
        model.config.use_cache = False
        order = list(range(len(train_ds)))
        random.Random(args.seed + epoch).shuffle(order)
        running, seen = 0.0, 0
        pbar = tqdm(order, desc=f"Epoka {epoch}/{args.epochs}")
        optimizer.zero_grad()
        for step, idx in enumerate(pbar, start=1):
            ex = train_ds[idx]
            inputs, plen = build_inputs(
                processor, process_vision_info, ex["image"], ex["make"], ex["model"]
            )
            labels = inputs["input_ids"].clone()
            labels[:, :plen] = -100  # strata tylko na odpowiedzi
            inputs = {k: v.to(model.device) for k, v in inputs.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(**inputs, labels=labels.to(model.device)).loss
            (loss / args.grad_accum).backward()
            if step == 1 and epoch == 1:
                with_grad = sum(p.grad is not None and bool(p.grad.abs().sum() > 0) for p in params)
                print(
                    f"Kontrola gradientów: {with_grad}/{len(params)} parametrów LoRA ma niezerowy gradient"
                )
                if with_grad == 0:
                    raise SystemExit("Gradienty LoRA są zerowe/None - trening nic by nie nauczył")
            running += loss.item()
            seen += 1
            if step % args.grad_accum == 0 or step == len(order):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
            pbar.set_postfix(loss=f"{running / seen:.4f}")

        val_acc = evaluate(model, processor, process_vision_info, val_ds, args.val_limit or None)
        history.append(
            {"epoch": epoch, "train_loss": round(running / seen, 4), "val_acc": round(val_acc, 4)}
        )
        print(
            f"Epoka {epoch}: train loss {running / seen:.4f} | val acc (marka+model) {val_acc:.4f}"
        )

        if val_acc > best_acc:
            best_acc, best_epoch, bad = val_acc, epoch, 0
            out_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(out_dir)
            print(f"  -> zapisano adapter: {out_dir}")
        else:
            bad += 1
            if bad >= args.patience:
                print("Early stopping")
                break

    meta = {
        "base_model": model_id,
        "args": vars(args),
        "qwen_min_pixels": s.qwen_min_pixels,
        "qwen_max_pixels": s.qwen_max_pixels,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "best_epoch": best_epoch,
        "best_val_acc": round(best_acc, 4),
        "started_at": started,
        "finished_at": datetime.now(UTC).isoformat(),
        "total_time_seconds": round(time.perf_counter() - t_start, 1),
    }
    (out_dir / "history.json").write_text(
        json.dumps({"meta": meta, "history": history}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Gotowe. Najlepsza val acc {best_acc:.4f} (epoka {best_epoch}).")


if __name__ == "__main__":
    main()
