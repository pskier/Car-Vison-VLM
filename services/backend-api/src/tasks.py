import base64
import hashlib
import os

import httpx

from src.celery_app import celery_app


def _image_hash(image_bytes: bytes) -> str:
    return hashlib.sha256(image_bytes).hexdigest()[:16]


@celery_app.task(bind=True, max_retries=2)
def run_traditional_pipeline(self, image_bytes: list):
    result = _call_ai_engine("traditional", image_bytes)
    return result


@celery_app.task(bind=True, max_retries=2)
def run_multimodal_pipeline(self, image_bytes: list):
    result = _call_ai_engine("multimodal", image_bytes)
    return result


@celery_app.task(bind=True, max_retries=2)
def run_qwen_vl_pipeline(self, image_bytes: list):
    result = _call_ai_engine("qwen_vl", image_bytes)
    return result


def _call_ai_engine(pipeline: str, image_bytes: list) -> dict:
    b64 = base64.b64encode(bytes(image_bytes)).decode()
    payload = {"pipeline": pipeline, "image_base64": b64}

    url = os.getenv("AI_ENGINE_URL", "http://ai-engine:9000") + "/predict"
    resp = httpx.post(url, json=payload, timeout=120.0)
    resp.raise_for_status()
    return resp.json()
