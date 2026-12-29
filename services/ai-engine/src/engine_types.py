from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class EngineOutput:
    make: str
    model: str
    confidence: float
    raw_output: str | None = None
    parse_ok: bool | None = None
    bbox: list[float] | None = None
    detected: bool | None = None
    extra: dict = field(default_factory=dict)
