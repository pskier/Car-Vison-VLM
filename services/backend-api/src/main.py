import uuid
from contextlib import asynccontextmanager

from celery.result import AsyncResult
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import select

from src.celery_app import celery_app
from src.database import async_session, init_db
from src.models import Listing, Prediction
from src.tasks import (
    _image_hash,
    run_multimodal_pipeline,
    run_qwen_vl_pipeline,
    run_traditional_pipeline,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_db()
    yield


app = FastAPI(title="Car Vision VLM", version="0.1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health():
    return {"status": "ok", "service": "backend-api"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    image_bytes = await file.read()
    request_id = str(uuid.uuid4())
    image_hash = _image_hash(image_bytes)
    image_bytes_list = list(image_bytes)

    traditional_task = run_traditional_pipeline.delay(image_bytes_list, image_hash, request_id)
    multimodal_task = run_multimodal_pipeline.delay(image_bytes_list, image_hash, request_id)
    qwen_vl_task = run_qwen_vl_pipeline.delay(image_bytes_list, image_hash, request_id)

    return {
        "request_id": request_id,
        "traditional_task_id": traditional_task.id,
        "multimodal_task_id": multimodal_task.id,
        "qwen_vl_task_id": qwen_vl_task.id,
        "status": "processing",
    }


@app.get("/results/{task_id}")
async def get_result(task_id: str):
    result = AsyncResult(task_id, app=celery_app)
    if result.failed():
        return {"status": "failed", "error": str(result.result)}
    if result.successful():
        return {"status": "completed", "result": result.result}
    return {"status": "pending"}


@app.get("/listings/{request_id}")
async def get_listings(request_id: str):
    async with async_session() as session:
        stmt = (
            select(Listing)
            .join(Prediction, Listing.prediction_id == Prediction.id)
            .where(Prediction.request_id == request_id)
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
                    "url": row.url,
                }
                for row in rows
            ],
        }
