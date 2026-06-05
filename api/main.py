import os
import shutil
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from typing import Literal
import uuid
from celery import Celery
from celery.result import AsyncResult
from celery_app import celery_app

app = FastAPI(title="AutoML Platform API")

# Configure the Celery Client (The Waiter's connection to the Ticket Rail)
broker_url = os.getenv("CELERY_BROKER_URL", "redis://redis:6379/0")
celery_app = Celery("automl_worker", broker=broker_url, backend=broker_url)
celery_app.conf.update(task_serializer="json", accept_content=["json"], result_serializer="json")

# Define the shared folder path
SHARED_DIR = "/app/shared"
os.makedirs(SHARED_DIR, exist_ok=True)

@app.post("/jobs", status_code=202)
async def submit_job(
    file: UploadFile = File(...),
    target_column: str = Form(...),
    task_type: Literal['classification', 'regression'] = Form(...),
    time_budget_seconds: int = Form(..., gt=0, le=3600)
):
    job_id = str(uuid.uuid4())
    
    # 1. Save the file to the shared volume
    file_extension = file.filename.split('.')[-1]
    file_path = os.path.join(SHARED_DIR, f"{job_id}.{file_extension}")
    
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
        
    # 2. Push the task to the Celery queue
    celery_app.send_task(
        "process_automl_job",
        args=[job_id, file_path, target_column, task_type, time_budget_seconds],
        task_id=job_id
    )
    
    return {"job_id": job_id, "status": "PENDING"}

@app.get("/jobs/{job_id}")
async def get_job_status(job_id: str):
    # Fetch the task state directly from Redis
    task = AsyncResult(job_id, app=celery_app)
    
    return {
        "job_id": job_id,
        "status": task.state
    }

@app.get("/jobs/{job_id}/results")
async def get_job_results(job_id: str):
    task = AsyncResult(job_id, app=celery_app)
    
    if task.state != "SUCCESS":
        raise HTTPException(status_code=400, detail=f"Job is not finished! Current status: {task.state}")
        
    # task.result contains the exact dictionary returned by tasks.py
    return task.result