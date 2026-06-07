import base64
from io import BytesIO

from fastapi import FastAPI
from PIL import Image

from src.pipeline_orchestrator import PipelineOrchestrator

app = FastAPI(title="AI Engine", version="0.1.0")


@app.on_event("startup")
async def startup():
    app.state.orchestrator = PipelineOrchestrator()


@app.get("/health")
async def health():
    return {"status": "ok", "service": "ai-engine"}


@app.post("/predict")
async def predict(payload: dict):
    pipeline_type = payload.get("pipeline", "traditional")
    image_b64 = payload.get("image_base64", "")

    image_bytes = base64.b64decode(image_b64)
    image = Image.open(BytesIO(image_bytes)).convert("RGB")

    orchestrator = app.state.orchestrator

    if pipeline_type == "traditional":
        result = await orchestrator.run_traditional(image)
    elif pipeline_type == "multimodal":
        result = await orchestrator.run_multimodal(image)
    elif pipeline_type == "qwen_vl":
        result = await orchestrator.run_qwen_vl(image)
    else:
        return {"error": f"Unknown pipeline: {pipeline_type}"}

    return result
