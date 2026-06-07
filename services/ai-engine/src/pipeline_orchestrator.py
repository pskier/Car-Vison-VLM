import time
from dataclasses import asdict, dataclass

import pynvml
import torch
from PIL import Image

from src.pipelines.multimodal import MultimodalPipeline
from src.pipelines.qwen_vl import QwenVLPipeline
from src.pipelines.traditional import TraditionalPipeline


@dataclass
class PredictionResult:
    pipeline: str
    make: str
    model: str
    confidence: float
    inference_time_ms: float
    vram_peak_mb: float
    bbox: list[float] | None = None


class PipelineOrchestrator:
    def __init__(self) -> None:
        self.traditional = TraditionalPipeline()
        self.multimodal = MultimodalPipeline()
        self.qwen_vl = QwenVLPipeline()
        try:
            pynvml.nvmlInit()
            self.device_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        except Exception:
            self.device_handle = None

    def _reset_vram_peak(self) -> None:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

    def _get_vram_peak(self) -> float:
        if torch.cuda.is_available():
            return torch.cuda.max_memory_allocated() / 1024**2
        return 0.0

    async def run_traditional(self, image: Image.Image) -> dict:
        self._reset_vram_peak()

        t0 = time.perf_counter()
        make, model, conf, bbox = self.traditional.predict(image)
        elapsed = (time.perf_counter() - t0) * 1000

        vram_peak = self._get_vram_peak()

        return asdict(
            PredictionResult(
                pipeline="traditional",
                make=make,
                model=model,
                confidence=conf,
                inference_time_ms=elapsed,
                vram_peak_mb=vram_peak,
                bbox=bbox,
            )
        )

    async def run_multimodal(self, image: Image.Image) -> dict:
        self._reset_vram_peak()

        t0 = time.perf_counter()
        make, model, conf = self.multimodal.predict(image)
        elapsed = (time.perf_counter() - t0) * 1000

        vram_peak = self._get_vram_peak()

        return asdict(
            PredictionResult(
                pipeline="multimodal",
                make=make,
                model=model,
                confidence=conf,
                inference_time_ms=elapsed,
                vram_peak_mb=vram_peak,
            )
        )

    async def run_qwen_vl(self, image: Image.Image) -> dict:
        self._reset_vram_peak()

        t0 = time.perf_counter()
        make, model, conf = self.qwen_vl.predict(image)
        elapsed = (time.perf_counter() - t0) * 1000

        vram_peak = self._get_vram_peak()

        return asdict(
            PredictionResult(
                pipeline="qwen_vl",
                make=make,
                model=model,
                confidence=conf,
                inference_time_ms=elapsed,
                vram_peak_mb=vram_peak,
            )
        )
