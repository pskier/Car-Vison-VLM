"""Qwen2.5-VL (4-bit): jeden model bazowy obsługuje warianty zero-shot, few-shot i LoRA."""

from __future__ import annotations

import contextlib
import logging
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

from src.engine_types import EngineOutput
from src.fewshot import ExemplarPool
from src.postprocessing.answer import interpret
from src.postprocessing.confidence import masked_mean, value_token_mask
from src.postprocessing.parse_utils import (
    PROMPT_CLOSED_TEMPLATE,
    PROMPT_OPEN,
    class_list_text,
    clean_response,
    parse_ok,
)
from src.registry import PipelineSpec
from src.settings import Settings

log = logging.getLogger(__name__)
MAX_NEW_TOKENS = 48


def model_id_for(size: str) -> str:
    return f"Qwen/Qwen2.5-VL-{size.upper()}-Instruct"


@dataclass
class Generation:
    text: str
    confidence: float


def answer_text(make: str, model: str) -> str:
    return f"Brand: {make}\nModel: {model}"


class QwenVLEngine:
    def __init__(self, settings: Settings, device: str, adapter_dir: Path | None = None) -> None:
        self.settings = settings
        self.device = device
        self.model_id = model_id_for(settings.qwen_size)

        quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            self.model_id,
            quantization_config=quant,
            device_map="auto",
            torch_dtype=torch.float16,
            revision=settings.qwen_revision,
        )
        self.has_adapter = False
        if adapter_dir is not None and (adapter_dir / "adapter_config.json").exists():
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, str(adapter_dir))
            self.has_adapter = True
            log.info("Załadowano adapter LoRA: %s", adapter_dir)
        self.model.eval()

        self.processor = AutoProcessor.from_pretrained(
            self.model_id,
            min_pixels=settings.qwen_min_pixels,
            max_pixels=settings.qwen_max_pixels,
            revision=settings.qwen_revision,
        )
        self.pool = ExemplarPool(settings.fewshot_dir)

    def generate(
        self,
        image: Image.Image,
        prompt: str,
        exemplars: list[tuple[str, str, Image.Image]] | None = None,
        use_adapter: bool = False,
    ) -> Generation:
        if use_adapter and not self.has_adapter:
            raise RuntimeError("Wariant LoRA wymaga adaptera, a nie został załadowany.")

        messages: list[dict] = []
        for make, model, ex_image in exemplars or []:
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": ex_image},
                        {"type": "text", "text": prompt},
                    ],
                }
            )
            messages.append(
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": answer_text(make, model)}],
                }
            )
        messages.append(
            {
                "role": "user",
                "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}],
            }
        )

        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, _ = process_vision_info(messages)
        inputs = self.processor(text=[text], images=image_inputs, return_tensors="pt").to(
            self.model.device
        )

        ctx = (
            self.model.disable_adapter()
            if (self.has_adapter and not use_adapter)
            else contextlib.nullcontext()
        )
        with torch.inference_mode(), ctx:
            out = self.model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                output_logits=True,
                return_dict_in_generate=True,
            )

        generated = out.sequences[0][inputs.input_ids.shape[1] :]
        tok = self.processor.tokenizer
        pieces = [tok.decode([int(t)], skip_special_tokens=True) for t in generated]
        probs = [
            float(torch.softmax(step[0].float(), dim=-1)[int(t)].item())
            for step, t in zip(out.logits, generated, strict=False)
        ]
        confidence = masked_mean(probs, value_token_mask(pieces)) if probs else 0.0
        return Generation(clean_response("".join(pieces)), confidence)

    def warmup(self, spec: PipelineSpec) -> None:
        self.predict(Image.new("RGB", (448, 448), (120, 120, 120)), spec, draw=0)

    def predict(self, image: Image.Image, spec: PipelineSpec, draw: int = 0) -> EngineOutput:
        prompt = (
            PROMPT_CLOSED_TEMPLATE.format(class_list=class_list_text())
            if spec.variant == "closed"
            else PROMPT_OPEN
        )
        exemplars: list[tuple[str, str, Image.Image]] = []
        used: list[str] = []
        if spec.uses_exemplars:
            if not self.pool:
                raise RuntimeError(
                    f"Pusta pula few-shot ({self.settings.fewshot_dir}). Uruchom scripts/build_fewshot_pool.py."
                )
            for ex, img in self.pool.sample(spec.k, draw, self.settings.fewshot_seed):
                exemplars.append((ex.make, ex.model, img))
                used.append(f"{ex.make} {ex.model}")
        gen = self.generate(image, prompt, exemplars, use_adapter=spec.requires_adapter)
        make, model = interpret(gen.text, fuzzy=self.settings.fuzzy_match)
        confidence = 0.0 if make == "unknown" else gen.confidence
        return EngineOutput(
            make, model, confidence, gen.text, parse_ok(gen.text), extra={"exemplars": used}
        )
