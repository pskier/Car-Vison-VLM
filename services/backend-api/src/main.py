import io
import json
import logging
import time
import uuid
from contextlib import asynccontextmanager

import httpx
import redis.asyncio as aioredis
from celery.result import AsyncResult
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError
from sqlalchemy import select

from src.celery_app import celery_app
from src.config import settings
from src.database import async_session, init_db
from src.models import Listing, Prediction, RequestListing
from src.tasks import _image_hash, run_pipeline

log = logging.getLogger("backend-api")

ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}
MAX_PIXELS = 50_000_000
Image.MAX_IMAGE_PIXELS = MAX_PIXELS

_pipelines_cache: dict = {"ts": 0.0, "data": []}


@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_db()
    app.state.redis = aioredis.from_url(settings.redis_url)
    yield
    await app.state.redis.aclose()


app = FastAPI(title="Car Vision VLM", version="0.2.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


async def _available_pipelines() -> list[dict]:
    now = time.monotonic()
    if now - _pipelines_cache["ts"] < settings.pipelines_cache_seconds and _pipelines_cache["data"]:
        return _pipelines_cache["data"]
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.get(f"{settings.ai_engine_url}/pipelines")
            resp.raise_for_status()
            data = resp.json()["pipelines"]
    except httpx.HTTPError as exc:
        raise HTTPException(503, f"ai-engine niedostępny: {type(exc).__name__}") from exc
    _pipelines_cache.update(ts=now, data=data)
    return data


def _validate_image(image_bytes: bytes) -> None:
    if len(image_bytes) > settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(413, f"Plik większy niż {settings.max_upload_mb:g} MB")
    if not image_bytes:
        raise HTTPException(400, "Pusty plik")
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            if img.format not in ALLOWED_FORMATS:
                raise HTTPException(
                    415, f"Nieobsługiwany format {img.format}; dozwolone: JPEG, PNG, WEBP"
                )
            img.verify()
    except HTTPException:
        raise
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError) as exc:
        raise HTTPException(400, "Plik nie jest poprawnym obrazem") from exc


@app.get("/health")
async def health():
    return {"status": "ok", "service": "backend-api"}


@app.get("/pipelines")
async def pipelines():
    return {"pipelines": await _available_pipelines()}


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    pipelines: str | None = Query(
        None,
        description="Lista id pipeline'ów rozdzielona przecinkami; domyślnie wszystkie dostępne",
    ),
):
    image_bytes = await file.read(int(settings.max_upload_mb * 1024 * 1024) + 1)
    _validate_image(image_bytes)

    available = {p["id"]: p for p in await _available_pipelines() if p.get("available")}
    if pipelines:
        requested = [p.strip() for p in pipelines.split(",") if p.strip()]
        unknown = [p for p in requested if p not in available]
        if unknown:
            raise HTTPException(422, f"Nieznane lub niedostępne pipeline'y: {unknown}")
    else:
        requested = list(available)
    if not requested:
        raise HTTPException(503, "Brak dostępnych pipeline'ów")

    request_id = str(uuid.uuid4())
    image_hash = _image_hash(image_bytes)
    r = app.state.redis
    await r.set(f"img:{request_id}", image_bytes, ex=settings.image_ttl_seconds)
    await r.sadd(f"req:{request_id}:expected", *requested)
    await r.expire(f"req:{request_id}:expected", settings.image_ttl_seconds)

    tasks = {}
    for pid in requested:
        tasks[pid] = run_pipeline.delay(pid, request_id, image_hash).id
    return {"request_id": request_id, "tasks": tasks, "status": "processing"}


@app.get("/results/{task_id}")
async def get_result(task_id: str):
    result = AsyncResult(task_id, app=celery_app)
    if result.failed():
        return {"status": "failed", "error": type(result.result).__name__}
    if result.successful():
        return {"status": "completed", "result": result.result}
    return {"status": "pending"}


def _prediction_dict(p: Prediction) -> dict:
    return {
        "pipeline": p.pipeline_type,
        "status": p.status,
        "error": p.error_message,
        "make": p.predicted_make,
        "model": p.predicted_model,
        "confidence": p.confidence,
        "inference_time_ms": p.inference_time_ms,
        "vram_model_mb": p.vram_model_mb,
        "vram_overhead_mb": p.vram_overhead_mb,
        "vram_peak_mb": p.vram_usage_mb,
        "parse_ok": p.parse_ok,
        "is_winner": p.is_winner,
        "options": json.loads(str(p.options)) if p.options else {},
    }


@app.get("/requests/{request_id}")
async def get_request(request_id: str):
    r = app.state.redis
    expected = {m.decode() for m in await r.smembers(f"req:{request_id}:expected")}
    async with async_session() as session:
        preds = (
            (await session.execute(select(Prediction).where(Prediction.request_id == request_id)))
            .scalars()
            .all()
        )
    done = {p.pipeline_type for p in preds}
    if not expected and not preds:
        raise HTTPException(404, "Nieznane zapytanie")
    complete = bool(expected) and expected <= done
    return {
        "request_id": request_id,
        "complete": complete,
        "pending": sorted(expected - done),
        "predictions": [_prediction_dict(p) for p in preds],
    }


@app.get("/listings/{request_id}")
async def get_listings(request_id: str):
    async with async_session() as session:
        stmt = (
            select(Listing)
            .join(RequestListing, RequestListing.listing_id == Listing.id)
            .where(RequestListing.request_id == request_id)
        )
        rows = (await session.execute(stmt)).scalars().all()
    return {
        "request_id": request_id,
        "listings": [
            {
                "source": row.source,
                "title": row.title,
                "price_pln": row.price_pln,
                "year": row.year,
                "mileage_km": row.mileage_km,
                "fuel_type": row.fuel_type,
                "gearbox": row.gearbox,
                "image_url": row.image_url,
                "url": row.url,
            }
            for row in rows
        ],
    }
