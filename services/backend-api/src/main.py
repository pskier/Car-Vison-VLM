import uuid
from contextlib import asynccontextmanager

from celery.result import AsyncResult
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from src.celery_app import celery_app
from src.database import init_db
from src.tasks import run_multimodal_pipeline, run_qwen_vl_pipeline, run_traditional_pipeline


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
    request_id = str(uuid.uuid4())[:8]

    traditional_task = run_traditional_pipeline.delay(list(image_bytes))
    multimodal_task = run_multimodal_pipeline.delay(list(image_bytes))
    qwen_vl_task = run_qwen_vl_pipeline.delay(list(image_bytes))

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
