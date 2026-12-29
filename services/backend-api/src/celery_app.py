from datetime import timedelta

from celery import Celery

from src.config import settings

celery_app = Celery("carvision", broker=settings.redis_url, backend=settings.redis_url)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    result_expires=3600,
    timezone="UTC",
    task_track_started=True,
    task_acks_late=True,
    worker_prefetch_multiplier=1,
    beat_schedule={
        "drain-scraper-results": {
            "task": "drain_scraper_results",
            "schedule": timedelta(seconds=15),
        },
    },
)

celery_app.autodiscover_tasks(["src"])
