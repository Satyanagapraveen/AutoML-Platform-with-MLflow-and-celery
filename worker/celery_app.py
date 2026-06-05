import os
from celery import Celery
broker_url=os.getenv("CELERY_BROKER_URL","redis://localhost:6379/0")
backend_url = os.getenv("CELERY_RESULT_BACKEND", "redis://redis:6379/0")
celery_app=Celery(
"automl_worker",
broker=broker_url,
backend=backend_url
)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
)