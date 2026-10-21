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
        try:
            pynvml.nvmlInit()
            self.device_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        except Exception:
            self.device_handle = None

        self._warmup_cuda()

        self._vram_by_pipeline: dict[str, float] = {}
        self.traditional = self._load_pipeline("traditional", TraditionalPipeline)
        self.multimodal = self._load_pipeline("multimodal", MultimodalPipeline)
        self.qwen_vl = self._load_pipeline("qwen_vl", QwenVLPipeline)

    def _warmup_cuda(self) -> None:
        if torch.cuda.is_available():
            torch.cuda.init()
            torch.zeros(1, device="cuda")
            torch.cuda.synchronize()

    def _gpu_used_mb(self) -> float:
        if self.device_handle is None:
            return 0.0
        try:
            info = pynvml.nvmlDeviceGetMemoryInfo(self.device_handle)
            return info.used / 1024**2
        except Exception:
            return 0.0

    def _load_pipeline(self, name: str, cls):
        before = self._gpu_used_mb()
        instance = cls()
        after = self._gpu_used_mb()
        self._vram_by_pipeline[name] = max(0.0, after - before)
        return instance

    def _get_vram_peak(self, name: str) -> float:
        return self._vram_by_pipeline.get(name, 0.0)

    async def run_traditional(self, image: Image.Image) -> dict:
        t0 = time.perf_counter()
        make, model, conf, bbox = self.traditional.predict(image)
        elapsed = (time.perf_counter() - t0) * 1000

        return asdict(
            PredictionResult(
                pipeline="traditional",
                make=make,
                model=model,
                confidence=conf,
                inference_time_ms=elapsed,
                vram_peak_mb=self._get_vram_peak("traditional"),
                bbox=bbox,
            )
        )

    async def run_multimodal(self, image: Image.Image) -> dict:
        t0 = time.perf_counter()
        make, model, conf = self.multimodal.predict(image)
        elapsed = (time.perf_counter() - t0) * 1000

        return asdict(
            PredictionResult(
                pipeline="multimodal",
                make=make,
                model=model,
                confidence=conf,
                inference_time_ms=elapsed,
                vram_peak_mb=self._get_vram_peak("multimodal"),
            )
        )

    async def run_qwen_vl(self, image: Image.Image) -> dict:
        t0 = time.perf_counter()
        make, model, conf = self.qwen_vl.predict(image)
        elapsed = (time.perf_counter() - t0) * 1000

        return asdict(
            PredictionResult(
                pipeline="qwen_vl",
                make=make,
                model=model,
                confidence=conf,
                inference_time_ms=elapsed,
                vram_peak_mb=self._get_vram_peak("qwen_vl"),
            )
        )
