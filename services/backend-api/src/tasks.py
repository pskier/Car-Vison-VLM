import base64
import hashlib
import json
import logging
import uuid
from datetime import UTC, datetime

import httpx
import redis as redis_lib
from sqlalchemy import func, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert

from src.celery_app import celery_app
from src.config import settings
from src.database import sync_session_factory
from src.models import Listing, Prediction, RequestListing
from src.winner import pick_winner

log = logging.getLogger(__name__)

RETRYABLE_STATUS = {500, 502, 504}
MAX_RETRIES = 2


def _image_hash(image_bytes: bytes) -> str:
    return hashlib.sha256(image_bytes).hexdigest()[:64]


def _redis() -> "redis_lib.Redis":
    return redis_lib.from_url(settings.redis_url)


def _call_ai_engine(pipeline: str, image_bytes: bytes, options: dict) -> dict:
    payload = {
        "pipeline": pipeline,
        "image_base64": base64.b64encode(image_bytes).decode(),
        "options": options,
    }
    resp = httpx.post(
        f"{settings.ai_engine_url}/predict",
        json=payload,
        timeout=settings.ai_engine_timeout_seconds,
    )
    resp.raise_for_status()
    return resp.json()


def _save_prediction(
    request_id: str, image_hash: str, pipeline: str, result: dict | None, error: str | None
) -> None:
    values: dict = {
        "id": uuid.uuid4(),
        "request_id": request_id,
        "image_hash": image_hash,
        "pipeline_type": pipeline,
        "status": "error" if error else "ok",
        "error_message": error,
        "created_at": datetime.now(UTC),
    }
    if result:
        values.update(
            predicted_make=result.get("make"),
            predicted_model=result.get("model"),
            confidence=result.get("confidence"),
            inference_time_ms=result.get("inference_time_ms"),
            vram_model_mb=result.get("vram_model_mb"),
            vram_overhead_mb=result.get("vram_overhead_mb"),
            vram_usage_mb=result.get("vram_peak_mb"),
            rank=result.get("rank", 100),
            raw_output=result.get("raw_output"),
            parse_ok=result.get("parse_ok"),
            options=json.dumps(result.get("options") or {}, ensure_ascii=False),
            bbox_coords=json.dumps(result.get("bbox")) if result.get("bbox") else None,
        )
    with sync_session_factory() as session:
        stmt = (
            pg_insert(Prediction)
            .values(**values)
            .on_conflict_do_nothing(index_elements=["request_id", "pipeline_type"])
        )
        session.execute(stmt)
        session.commit()


def _aggregate_and_dispatch(request_id: str) -> None:
    """Gdy wszystkie pipeline'y zakończyły pracę (także błędem), wybiera zwycięzcę i woła scraper."""
    r = _redis()
    expected = r.scard(f"req:{request_id}:expected")
    with sync_session_factory() as session:
        done = session.scalar(
            select(func.count()).select_from(Prediction).where(Prediction.request_id == request_id)
        )
        if not expected or (done or 0) < expected:
            return
        # atomowo: tylko jedno zadanie wysyła zlecenie do scrapera, nawet przy concurrency > 1
        if not r.set(f"req:{request_id}:dispatched", 1, nx=True, ex=settings.image_ttl_seconds):
            return

        preds = list(session.scalars(select(Prediction).where(Prediction.request_id == request_id)))
        winner = pick_winner(preds)
        if winner is None:
            return
        session.execute(update(Prediction).where(Prediction.id == winner.id).values(is_winner=True))
        session.commit()
        r.lpush(
            "scraper:queue",
            json.dumps(
                {
                    "request_id": request_id,
                    "prediction_id": str(winner.id),
                    "make": winner.predicted_make,
                    "model": winner.predicted_model,
                }
            ),
        )


@celery_app.task(bind=True, name="run_pipeline", max_retries=MAX_RETRIES)
def run_pipeline(
    self, pipeline_id: str, request_id: str, image_hash: str, options: dict | None = None
):
    options = options or {}
    image = _redis().get(f"img:{request_id}")
    if image is None:
        error = "Obraz wygasł w kolejce (TTL) - wyślij zdjęcie ponownie"
        _save_prediction(request_id, image_hash, pipeline_id, None, error)
        _aggregate_and_dispatch(request_id)
        return {"error": error, "pipeline": pipeline_id}

    try:
        result = _call_ai_engine(pipeline_id, image, options)
    except (httpx.TransportError, httpx.HTTPStatusError) as exc:
        retryable = isinstance(exc, httpx.TransportError) or (
            exc.response.status_code in RETRYABLE_STATUS
        )
        if retryable and self.request.retries < MAX_RETRIES:
            raise self.retry(exc=exc, countdown=5 * (self.request.retries + 1)) from exc
        log.warning("Pipeline %s nie powiódł się: %s", pipeline_id, exc)
        error = f"{type(exc).__name__}"
        if isinstance(exc, httpx.HTTPStatusError):
            error += f" HTTP {exc.response.status_code}"
        _save_prediction(request_id, image_hash, pipeline_id, None, error)
        _aggregate_and_dispatch(request_id)
        return {"error": error, "pipeline": pipeline_id}

    _save_prediction(request_id, image_hash, pipeline_id, result, None)
    _aggregate_and_dispatch(request_id)
    return result


@celery_app.task(name="drain_scraper_results")
def drain_scraper_results():
    r = _redis()
    processing = "scraper:results:processing"
    while True:
        raw = r.lmove("scraper:results", processing, "RIGHT", "LEFT")
        if raw is None:
            break
        try:
            payload = json.loads(raw)
            request_id = str(payload.get("request_id") or "")
            if not request_id:
                raise ValueError("brak request_id w wyniku scrapera")
            with sync_session_factory() as session:
                for item in payload.get("listings", []):
                    url = item.get("url")
                    if not url:
                        continue
                    values = {
                        "id": uuid.uuid4(),
                        "source": "otomoto",
                        "title": item.get("title"),
                        "price_pln": item.get("price_pln"),
                        "year": item.get("year"),
                        "mileage_km": item.get("mileage_km"),
                        "fuel_type": item.get("fuel_type"),
                        "gearbox": item.get("gearbox"),
                        "image_url": item.get("image_url"),
                        "url": url,
                        "scraped_at": datetime.now(UTC),
                    }
                    stmt = (
                        pg_insert(Listing)
                        .values(**values)
                        .on_conflict_do_update(
                            index_elements=["url"],
                            set_={
                                "price_pln": values["price_pln"],
                                "scraped_at": values["scraped_at"],
                            },
                        )
                        .returning(Listing.id)
                    )
                    listing_id = session.execute(stmt).scalar_one()
                    session.execute(
                        pg_insert(RequestListing)
                        .values(request_id=request_id, listing_id=listing_id)
                        .on_conflict_do_nothing(index_elements=["request_id", "listing_id"])
                    )
                session.commit()
            r.lrem(processing, 1, raw)
        except Exception:
            log.exception("Nie udało się zapisać wyniku scrapera (zostaje w %s)", processing)
