"""Konfiguracja silnika AI wyłącznie ze zmiennych środowiskowych (bez zależności od torch)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parents[1]


def _bool(name: str, default: bool) -> bool:
    return os.getenv(name, "1" if default else "0").strip().lower() in {"1", "true", "yes", "on"}


def _list(name: str) -> list[str]:
    return [x.strip() for x in os.getenv(name, "").split(",") if x.strip()]


@dataclass(frozen=True)
class Settings:
    qwen_size: str = field(default_factory=lambda: os.getenv("QWEN_SIZE", "7b").lower())
    enabled_pipelines: list[str] = field(default_factory=lambda: _list("ENABLED_PIPELINES"))
    winner_priority: list[str] = field(default_factory=lambda: _list("WINNER_PRIORITY"))
    fewshot_k: int = field(default_factory=lambda: int(os.getenv("FEWSHOT_K", "3")))
    fewshot_seed: int = field(default_factory=lambda: int(os.getenv("FEWSHOT_SEED", "42")))
    fuzzy_match: bool = field(default_factory=lambda: _bool("FUZZY_MATCH", False))
    moondream_revision: str | None = field(
        default_factory=lambda: os.getenv("MOONDREAM_REVISION") or None
    )
    qwen_revision: str | None = field(default_factory=lambda: os.getenv("QWEN_REVISION") or None)
    max_image_mb: float = field(default_factory=lambda: float(os.getenv("MAX_IMAGE_MB", "10")))
    qwen_min_pixels: int = field(
        default_factory=lambda: int(os.getenv("QWEN_MIN_PIXELS", str(256 * 28 * 28)))
    )
    qwen_max_pixels: int = field(
        default_factory=lambda: int(os.getenv("QWEN_MAX_PIXELS", str(640 * 28 * 28)))
    )
    warmup: bool = field(default_factory=lambda: _bool("WARMUP", True))
    weights_dir: Path = field(
        default_factory=lambda: Path(
            os.getenv("WEIGHTS_DIR", str(APP_ROOT / "training" / "weights"))
        )
    )
    fewshot_dir: Path = field(
        default_factory=lambda: Path(__file__).resolve().parent / "fewshot_pool"
    )

    @property
    def cnn_weights(self) -> Path:
        return self.weights_dir / "efficientnetv2_l_cars.pth"

    @property
    def adapter_dir(self) -> Path:
        return Path(
            os.getenv(
                "QWEN_ADAPTER_DIR", str(self.weights_dir / f"qwen2_5_vl_{self.qwen_size}_lora")
            )
        )


def get_settings() -> Settings:
    return Settings()
