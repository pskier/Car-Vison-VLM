import time
from dataclasses import asdict, dataclass

import pynvml
from PIL import Image

from src.pipelines.multimodal import MultimodalPipeline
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
    def __init__(self):
        self.traditional = TraditionalPipeline()
        self.multimodal = MultimodalPipeline()
        try:
            pynvml.nvmlInit()
            self.device_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        except Exception:
            self.device_handle = None

    def _get_vram_usage(self) -> float:
        if self.device_handle is None:
            return 0.0
        info = pynvml.nvmlDeviceGetMemoryInfo(self.device_handle)
        return info.used / 1024**2

    async def run_traditional(self, image: Image.Image) -> dict:
        vram_before = self._get_vram_usage()
        t0 = time.perf_counter()
        make, model, conf, bbox = self.traditional.predict(image)
        elapsed = (time.perf_counter() - t0) * 1000
        vram_after = self._get_vram_usage()
        return asdict(
            PredictionResult(
                pipeline="traditional",
                make=make,
                model=model,
                confidence=conf,
                inference_time_ms=elapsed,
                vram_peak_mb=vram_after - vram_before,
                bbox=bbox,
            )
        )

    async def run_multimodal(self, image: Image.Image) -> dict:
        vram_before = self._get_vram_usage()
        t0 = time.perf_counter()
        make, model, conf = self.multimodal.predict(image)
        elapsed = (time.perf_counter() - t0) * 1000
        vram_after = self._get_vram_usage()
        return asdict(
            PredictionResult(
                pipeline="multimodal",
                make=make,
                model=model,
                confidence=conf,
                inference_time_ms=elapsed,
                vram_peak_mb=vram_after - vram_before,
            )
        )
