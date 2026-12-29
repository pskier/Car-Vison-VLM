from __future__ import annotations

import base64
import binascii
import logging
from contextlib import asynccontextmanager
from io import BytesIO

from fastapi import FastAPI, HTTPException, Request
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

from src.settings import get_settings

log = logging.getLogger("ai-engine")


class PredictRequest(BaseModel):
    pipeline: str = Field(min_length=1, max_length=64)
    image_base64: str = Field(min_length=8)
    options: dict = Field(default_factory=dict)


@asynccontextmanager
async def lifespan(app: FastAPI):
    from src.pipeline_orchestrator import PipelineOrchestrator

    app.state.orchestrator = PipelineOrchestrator()
    yield


app = FastAPI(title="AI Engine", version="0.2.0", lifespan=lifespan)


@app.get("/health")
def health(request: Request):
    orch = getattr(request.app.state, "orchestrator", None)
    return {
        "status": "ok",
        "service": "ai-engine",
        "pipelines": [s.id for s in orch.available_specs()] if orch else [],
    }


@app.get("/pipelines")
def pipelines(request: Request):
    return {"pipelines": request.app.state.orchestrator.describe()}


def _decode_image(b64: str) -> Image.Image:
    limit = int(get_settings().max_image_mb * 1024 * 1024)
    if len(b64) > limit * 4 // 3 + 16:
        raise HTTPException(status_code=413, detail="Obraz za duży")
    try:
        raw = base64.b64decode(b64, validate=True)
        image = Image.open(BytesIO(raw))
        image.load()
        return image.convert("RGB")
    except (binascii.Error, UnidentifiedImageError, OSError, ValueError) as e:
        raise HTTPException(status_code=422, detail="Nieprawidłowy obraz") from e


@app.post("/predict")
def predict(payload: PredictRequest, request: Request):
    # zwykłe `def`: FastAPI uruchamia je w puli wątków, więc /health odpowiada w trakcie inferencji
    from src.pipeline_orchestrator import PipelineUnavailableError

    orch = request.app.state.orchestrator
    image = _decode_image(payload.image_base64)
    try:
        return orch.run(payload.pipeline, image, payload.options)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=f"Nieznany pipeline: {payload.pipeline}") from e
    except PipelineUnavailableError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e
