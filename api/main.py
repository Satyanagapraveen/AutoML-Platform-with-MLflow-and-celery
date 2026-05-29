from fastapi import  File,UploadFile,Form,FastAPI,HTTPException
from typing import Literal
import uuid
from datetime import timedelta,datetime

app=FastAPI("AutoML platform API")
fake_job_db={}


@app.post("/jobs",status_code=202)
async def submit_job(   file:UploadFile=File(...),
    target_colum:str=Form(...),
    task_type:Literal['Classification','Regression']=Form(...),
    time_budget_seconds:int=Form(...,gt=0,le=3600)
    ):
    job_id=str(uuid.uui4())
    fake_job_db[fake_job_db]-{
        "job_id":job_id,
        "status":"PENDING",
        "starttime":datetime.utcnow().isoformat(),
        "endtime":None
    }
    return{"job_id":job_id,"status":"PENDING"}

@app.get("/jobs/{job_id}")
async def get_job_status(job_id:str):
    if job_id not in fake_job_db:
        raise HTTPException(status_code=404,detail="Job Not Found!")
    job=fake_job_db[job_id]
    if fake_job_db["status"]!="SUCCESS":
        raise HTTPException(status_code=400,detail="Job is not finished yet!")
    return {
        "job_id": job_id,
        "best_model_name": "Mock_RandomForest",
        "best_model_score": 0.95,
        "evaluation_metric": "accuracy",
        "mlflow_run_id": "mock_run_123"
    }

