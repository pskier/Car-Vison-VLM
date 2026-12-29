"""Moondream2 (zero-shot): wariant otwarty i dwukrokowy z listą modeli dla rozpoznanej marki."""

from __future__ import annotations

import logging

import torch
from PIL import Image
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.engine_types import EngineOutput
from src.postprocessing.alias_map import normalize_make, normalize_model
from src.postprocessing.answer import interpret
from src.postprocessing.parse_utils import (
    BRAND_MODELS,
    PROMPT_BRAND_ONLY,
    PROMPT_MODEL_CONSTRAINED_TEMPLATE,
    PROMPT_OPEN,
    clean_response,
    parse_brand,
    parse_model,
    parse_ok,
)
from src.settings import Settings

log = logging.getLogger(__name__)
MODEL_ID = "vikhyatk/moondream2"


class MoondreamEngine:
    def __init__(self, settings: Settings, device: str) -> None:
        self.device = device
        self.fuzzy = settings.fuzzy_match
        kwargs: dict = {"trust_remote_code": True, "dtype": torch.float16}
        tok_kwargs: dict = {}
        if settings.moondream_revision:
            kwargs["revision"] = tok_kwargs["revision"] = settings.moondream_revision
        else:
            log.warning(
                "MOONDREAM_REVISION nie ustawione - ładowany jest najnowszy kod zdalny (trust_remote_code). "
                "Dla powtarzalności wyników przypnij rewizję (hash z katalogu snapshots w cache HF)."
            )
        self.model = AutoModelForCausalLM.from_pretrained(MODEL_ID, **kwargs).to(device)
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, **tok_kwargs)

    def _ask(self, image: Image.Image, prompt: str) -> str:
        with torch.no_grad():
            answer = self.model.answer_question(image, prompt, self.tokenizer)
        return clean_response(answer)

    def warmup(self) -> None:
        self.predict(Image.new("RGB", (448, 448), (120, 120, 120)), "open")

    def predict(self, image: Image.Image, variant: str) -> EngineOutput:
        if variant == "two_step":
            return self._two_step(image)
        raw = self._ask(image, PROMPT_OPEN)
        make, model = interpret(raw, fuzzy=self.fuzzy)
        return EngineOutput(make, model, self._confidence(make), raw, parse_ok(raw))

    def _two_step(self, image: Image.Image) -> EngineOutput:
        step1 = self._ask(image, PROMPT_BRAND_ONLY)
        brand = normalize_make(parse_brand(step1), fuzzy=self.fuzzy)
        if brand == "unknown":
            return EngineOutput("unknown", "unknown", 0.0, step1, False)
        canon = next((b for b in BRAND_MODELS if b.lower() == brand), None)
        if canon is None:
            return EngineOutput(brand, "unknown", 1.0, step1, True)
        step2 = self._ask(
            image,
            PROMPT_MODEL_CONSTRAINED_TEMPLATE.format(brand=canon, model_list=BRAND_MODELS[canon]),
        )
        model = normalize_model(parse_model(step2), brand, fuzzy=self.fuzzy)
        return EngineOutput(brand, model, 1.0, f"{step1} || {step2}", model != "unknown")

    @staticmethod
    def _confidence(make: str) -> float:
        # API answer_question nie zwraca prawdopodobieństw: pewność jest binarna (0/1).
        return 0.0 if make.lower() == "unknown" else 1.0
