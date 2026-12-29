"""Orkiestrator: ładuje silniki, mierzy czas i VRAM, uruchamia pipeline'y z rejestru."""

from __future__ import annotations

import gc
import logging
import threading
import time
from dataclasses import asdict, dataclass, field

import torch
from PIL import Image

from src.classes import canonicalize
from src.engine_types import EngineOutput
from src.registry import PipelineSpec, enabled_specs
from src.settings import Settings, get_settings

log = logging.getLogger(__name__)
MB = 1024**2


class PipelineUnavailableError(RuntimeError):
    pass


@dataclass
class PredictionResult:
    pipeline: str
    make: str
    model: str
    confidence: float
    inference_time_ms: float
    vram_model_mb: (
        float  # pamięć zajęta przez wagi silnika (torch.cuda.memory_allocated po załadowaniu)
    )
    vram_overhead_mb: (
        float  # dodatkowy szczyt pamięci podczas jednego zapytania (aktywacje, KV-cache)
    )
    vram_peak_mb: (
        float  # vram_model_mb + vram_overhead_mb: szacunek pamięci potrzebnej pipeline'owi
    )
    rank: int = 100
    bbox: list[float] | None = None
    raw_output: str | None = None
    parse_ok: bool | None = None
    options: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return asdict(self)


def _alloc_mb() -> float:
    return torch.cuda.memory_allocated() / MB if torch.cuda.is_available() else 0.0


class PipelineOrchestrator:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.specs: list[PipelineSpec] = enabled_specs(self.settings)
        self.engines: dict[str, object] = {}
        self.model_mb: dict[str, float] = {}
        self.unavailable: dict[str, str] = {}
        self._lock = threading.Lock()  # jeden GPU = jedno zapytanie naraz (poprawny pomiar VRAM)

        needed = {s.engine for s in self.specs}
        for name in ("traditional", "moondream", "qwen"):
            if name in needed:
                self._try_load(name)
        for spec in self.specs:
            if spec.requires_adapter and not getattr(
                self.engines.get("qwen"), "has_adapter", False
            ):
                self.unavailable[spec.id] = (
                    f"brak adaptera LoRA w {self.settings.adapter_dir} (uruchom training/train_vlm_lora.py)"
                )
        if self.settings.warmup:
            self._warmup()

    def _try_load(self, name: str) -> None:
        """Awaria jednego silnika nie może zatrzymać pozostałych: jego pipeline'y są niedostępne."""
        try:
            self._load(name)
        except Exception as exc:
            log.exception("Nie udało się załadować silnika %s", name)
            self.engines.pop(name, None)
            if self.device == "cuda":
                gc.collect()
                torch.cuda.empty_cache()
            reason = f"błąd ładowania silnika {name}: {type(exc).__name__}: {exc}"
            for spec in self.specs:
                if spec.engine == name:
                    self.unavailable[spec.id] = reason

    def _load(self, name: str) -> None:
        if self.device == "cuda":
            torch.cuda.synchronize()
        gc.collect()
        before = _alloc_mb()
        if name == "traditional":
            from src.pipelines.traditional import TraditionalEngine

            engine: object = TraditionalEngine(self.settings, self.device)
            engine.warmup()  # type: ignore[attr-defined]
        elif name == "moondream":
            from src.pipelines.moondream import MoondreamEngine

            engine = MoondreamEngine(self.settings, self.device)
        else:
            from src.pipelines.qwen_vl import QwenVLEngine

            adapter = self.settings.adapter_dir
            engine = QwenVLEngine(self.settings, self.device, adapter if adapter.exists() else None)
        gc.collect()
        if self.device == "cuda":
            torch.cuda.synchronize()
        self.engines[name] = engine
        self.model_mb[name] = max(0.0, _alloc_mb() - before)
        log.info("Silnik %s załadowany: %.0f MB", name, self.model_mb[name])

    def _warmup(self) -> None:
        for spec in self.available_specs():
            try:
                self._dispatch(spec, Image.new("RGB", (640, 480), (120, 120, 120)), {})
            except Exception:
                log.exception("Rozgrzewka pipeline'u %s nie powiodła się", spec.id)

    def available_specs(self) -> list[PipelineSpec]:
        return [s for s in self.specs if s.id not in self.unavailable]

    def describe(self) -> list[dict]:
        return [
            {
                **s.as_dict(),
                "available": s.id not in self.unavailable,
                "reason": self.unavailable.get(s.id),
                "vram_model_mb": round(self.model_mb.get(s.engine, 0.0), 1),
            }
            for s in self.specs
        ]

    def _dispatch(self, spec: PipelineSpec, image: Image.Image, options: dict) -> EngineOutput:
        engine = self.engines[spec.engine]
        if spec.engine == "traditional":
            return engine.predict(image)  # type: ignore[attr-defined]
        if spec.engine == "moondream":
            return engine.predict(image, spec.variant)  # type: ignore[attr-defined]
        return engine.predict(image, spec, int(options.get("fewshot_draw", 0)))  # type: ignore[attr-defined]

    def run(self, pipeline_id: str, image: Image.Image, options: dict | None = None) -> dict:
        options = options or {}
        spec = next((s for s in self.specs if s.id == pipeline_id), None)
        if spec is None:
            raise KeyError(pipeline_id)
        if spec.id in self.unavailable:
            raise PipelineUnavailableError(self.unavailable[spec.id])

        with self._lock:
            cuda = self.device == "cuda"
            if cuda:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                base = _alloc_mb()
            t0 = time.perf_counter()
            out = self._dispatch(spec, image, options)
            if cuda:
                torch.cuda.synchronize()
            elapsed = (time.perf_counter() - t0) * 1000
            overhead = max(0.0, torch.cuda.max_memory_allocated() / MB - base) if cuda else 0.0

        make, model = canonicalize(out.make, out.model)
        model_mb = self.model_mb.get(spec.engine, 0.0)
        extra_opts = dict(options)
        if out.extra.get("exemplars"):
            extra_opts["exemplars"] = out.extra["exemplars"]
        return PredictionResult(
            pipeline=spec.id,
            make=make,
            model=model,
            confidence=out.confidence,
            inference_time_ms=elapsed,
            vram_model_mb=round(model_mb, 1),
            vram_overhead_mb=round(overhead, 1),
            vram_peak_mb=round(model_mb + overhead, 1),
            rank=spec.rank,
            bbox=out.bbox,
            raw_output=out.raw_output,
            parse_ok=out.parse_ok,
            options=extra_opts,
        ).as_dict()
