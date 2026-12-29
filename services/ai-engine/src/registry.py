"""Rejestr pipeline'ów: jedno źródło nazw, etykiet i metadanych (backend, frontend i testy go czytają)."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from src.settings import Settings, get_settings


@dataclass(frozen=True)
class PipelineSpec:
    id: str
    label: str
    model: str  # nazwa modelu do wykresów
    engine: str  # traditional | moondream | qwen
    adaptation: str  # fine-tuned | zero-shot | zero-shot (lista klas) | few-shot | LoRA
    variant: str  # wariant wewnątrz silnika
    rank: int = 100  # priorytet zwycięzcy (mniejszy = ważniejszy)
    k: int = 0  # liczba przykładów few-shot
    uses_exemplars: bool = False
    requires_adapter: bool = False

    def as_dict(self) -> dict:
        return asdict(self)


def build_registry(settings: Settings | None = None) -> list[PipelineSpec]:
    s = settings or get_settings()
    size = s.qwen_size
    qname = f"Qwen2.5-VL {size.upper()}"
    qid = f"qwen2_5_vl_{size}"
    k = s.fewshot_k

    specs = [
        PipelineSpec(
            id="yolov10x_effnetv2l_ft",
            label="YOLOv10x + EfficientNetV2-L (fine-tuned)",
            model="YOLOv10x + EfficientNetV2-L",
            engine="traditional",
            adaptation="fine-tuned",
            variant="default",
            rank=2,
        ),
        PipelineSpec(
            id="moondream2_zs",
            label="Moondream2 (zero-shot)",
            model="Moondream2",
            engine="moondream",
            adaptation="zero-shot",
            variant="open",
            rank=7,
        ),
        PipelineSpec(
            id="moondream2_2step",
            label="Moondream2 (zero-shot, dwukrokowy, lista modeli)",
            model="Moondream2",
            engine="moondream",
            adaptation="zero-shot (lista klas)",
            variant="two_step",
            rank=6,
        ),
        PipelineSpec(
            id=f"{qid}_zs",
            label=f"{qname} (zero-shot)",
            model=qname,
            engine="qwen",
            adaptation="zero-shot",
            variant="open",
            rank=4,
        ),
        PipelineSpec(
            id=f"{qid}_zs_list",
            label=f"{qname} (zero-shot, lista klas)",
            model=qname,
            engine="qwen",
            adaptation="zero-shot (lista klas)",
            variant="closed",
            rank=5,
        ),
        PipelineSpec(
            id=f"{qid}_fs{k}",
            label=f"{qname} (few-shot, k={k})",
            model=qname,
            engine="qwen",
            adaptation=f"few-shot k={k}",
            variant="fewshot",
            rank=3,
            k=k,
            uses_exemplars=True,
        ),
        PipelineSpec(
            id=f"{qid}_lora",
            label=f"{qname} + LoRA (fine-tuned)",
            model=qname,
            engine="qwen",
            adaptation="LoRA",
            variant="lora",
            rank=1,
            requires_adapter=True,
        ),
    ]
    if s.winner_priority:
        order = {pid: i + 1 for i, pid in enumerate(s.winner_priority)}
        specs = [
            PipelineSpec(**{**sp.as_dict(), "rank": order.get(sp.id, 100 + sp.rank)})
            for sp in specs
        ]
    return specs


def get_spec(pipeline_id: str, settings: Settings | None = None) -> PipelineSpec | None:
    return next((s for s in build_registry(settings) if s.id == pipeline_id), None)


def enabled_specs(settings: Settings | None = None) -> list[PipelineSpec]:
    s = settings or get_settings()
    specs = build_registry(s)
    if not s.enabled_pipelines or s.enabled_pipelines == ["all"]:
        return specs
    wanted = set(s.enabled_pipelines)
    unknown = wanted - {sp.id for sp in specs}
    if unknown:
        raise ValueError(f"ENABLED_PIPELINES zawiera nieznane identyfikatory: {sorted(unknown)}")
    return [sp for sp in specs if sp.id in wanted]
