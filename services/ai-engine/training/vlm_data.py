"""Dane do QLoRA dla Qwen2.5-VL: przykłady czat (obraz + prompt -> `Brand: X\\nModel: Y`)."""

import csv
import random
from pathlib import Path

from config import ROOT
from PIL import Image, ImageEnhance
from src.postprocessing.parse_utils import PROMPT_OPEN
from torch.utils.data import Dataset

EOT = "<|im_end|>"


def answer_text(make: str, model: str) -> str:
    return f"Brand: {make}\nModel: {model}"


class VLMDataset(Dataset):
    def __init__(
        self, csv_path: Path, augment: bool = False, limit: int | None = None, seed: int = 42
    ):
        with open(csv_path, newline="", encoding="utf-8") as f:
            self.rows = list(csv.DictReader(f))
        if limit:
            random.Random(seed).shuffle(self.rows)
            self.rows = self.rows[:limit]
        self.augment = augment
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict:
        row = self.rows[idx]
        image = Image.open(ROOT / row["filename"]).convert("RGB")
        if self.augment:
            if self.rng.random() < 0.5:
                image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            image = ImageEnhance.Brightness(image).enhance(self.rng.uniform(0.85, 1.15))
            image = ImageEnhance.Contrast(image).enhance(self.rng.uniform(0.85, 1.15))
        return {
            "image": image,
            "make": row["make"],
            "model": row["model"],
            "label_id": int(row["label_id"]),
        }


def build_inputs(
    processor,
    process_vision_info,
    image: Image.Image,
    make: str | None = None,
    model: str | None = None,
):
    """Zwraca (inputs, prompt_len). Gdy podano odpowiedź - dokleja ją i kończy tokenem <|im_end|>."""
    messages = [
        {
            "role": "user",
            "content": [{"type": "image", "image": image}, {"type": "text", "text": PROMPT_OPEN}],
        }
    ]
    prompt_text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    image_inputs, _ = process_vision_info(messages)
    prompt_inputs = processor(text=[prompt_text], images=image_inputs, return_tensors="pt")
    if make is None or model is None:
        return prompt_inputs, prompt_inputs["input_ids"].shape[1]
    full_text = prompt_text + answer_text(make, model) + EOT
    inputs = processor(text=[full_text], images=image_inputs, return_tensors="pt")
    return inputs, prompt_inputs["input_ids"].shape[1]
