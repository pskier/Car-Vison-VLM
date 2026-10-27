import base64
import hashlib
import json
import uuid
from datetime import UTC, datetime

import httpx
import redis as redis_lib
from sqlalchemy.dialects.postgresql import insert as pg_insert

from src.celery_app import celery_app
from src.config import settings
from src.database import sync_session_factory
from src.models import Listing, Prediction

PIPELINES = ("traditional", "multimodal", "qwen_vl")
PIPELINE_PRIORITY = ("qwen_vl", "traditional", "multimodal")


def _image_hash(image_bytes: bytes) -> str:
    return hashlib.sha256(image_bytes).hexdigest()[:64]


def _call_ai_engine(pipeline: str, image_bytes: list) -> dict:
    b64 = base64.b64encode(bytes(image_bytes)).decode()
    payload = {"pipeline": pipeline, "image_base64": b64}

    resp = httpx.post(f"{settings.ai_engine_url}/predict", json=payload, timeout=120.0)
    resp.raise_for_status()
    return resp.json()


def _save_prediction(request_id: str, image_hash: str, pipeline: str, result: dict) -> None:
    session = sync_session_factory()
    try:
        pred = Prediction(
            request_id=request_id,
            image_hash=image_hash,
            pipeline_type=pipeline,
            predicted_make=result.get("make"),
            predicted_model=result.get("model"),
            confidence=result.get("confidence"),
            inference_time_ms=result.get("inference_time_ms"),
            vram_usage_mb=result.get("vram_peak_mb"),
        )
        session.add(pred)
        session.commit()
    finally:
        session.close()


def _pick_winner(preds: list[Prediction]) -> Prediction | None:
    for pipeline_type in PIPELINE_PRIORITY:
        for pred in preds:
            make = pred.predicted_make
            if pred.pipeline_type == pipeline_type and make and make.lower() != "unknown":
                return pred
    return None


def _aggregate_and_dispatch(request_id: str) -> None:
    session = sync_session_factory()
    try:
        preds = session.query(Prediction).filter_by(request_id=request_id).all()
        if len(preds) < len(PIPELINES):
            return

        winner = _pick_winner(preds)
        if winner is None:
            return

        session.query(Prediction).filter(Prediction.id == winner.id).update({"is_winner": True})
        session.commit()

        make = winner.predicted_make
        model = winner.predicted_model
        if make and make.lower() != "unknown":
            redis_lib.from_url(settings.redis_url).lpush(
                "scraper:queue",
                json.dumps({"prediction_id": str(winner.id), "make": make, "model": model}),
            )
    finally:
        session.close()


def _run_pipeline(pipeline: str, image_bytes: list, image_hash: str, request_id: str) -> dict:
    result = _call_ai_engine(pipeline, image_bytes)
    _save_prediction(request_id, image_hash, pipeline, result)
    _aggregate_and_dispatch(request_id)
    return result


@celery_app.task(bind=True, max_retries=2)
def run_traditional_pipeline(self, image_bytes: list, image_hash: str, request_id: str):
    return _run_pipeline("traditional", image_bytes, image_hash, request_id)


@celery_app.task(bind=True, max_retries=2)
def run_multimodal_pipeline(self, image_bytes: list, image_hash: str, request_id: str):
    return _run_pipeline("multimodal", image_bytes, image_hash, request_id)


@celery_app.task(bind=True, max_retries=2)
def run_qwen_vl_pipeline(self, image_bytes: list, image_hash: str, request_id: str):
    return _run_pipeline("qwen_vl", image_bytes, image_hash, request_id)


@celery_app.task(name="drain_scraper_results")
def drain_scraper_results():
    r = redis_lib.from_url(settings.redis_url)
    session = sync_session_factory()
    try:
        while True:
            raw = r.rpop("scraper:results")
            if raw is None:
                break

            payload = json.loads(raw)
            try:
                prediction_id = uuid.UUID(str(payload.get("prediction_id")))
            except (ValueError, TypeError, AttributeError):
                continue

            for item in payload.get("listings", []):
                stmt = (
                    pg_insert(Listing)
                    .values(
                        id=uuid.uuid4(),
                        prediction_id=prediction_id,
                        source="otomoto",
                        title=item.get("title"),
                        price_pln=item.get("price_pln"),
                        year=item.get("year"),
                        mileage_km=item.get("mileage_km"),
                        fuel_type=item.get("fuel_type"),
                        url=item.get("url"),
                        scraped_at=datetime.now(UTC),
                    )
                    .on_conflict_do_nothing(index_elements=["url"])
                )
                session.execute(stmt)
            session.commit()
    finally:
        session.close()
