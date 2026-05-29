from fastapi import  File,UploadFile,Form,FastAPI
from typing import Literal
app=FastAPI()

@app.post("/jobs",status_code=202)
async def submit(   file:UploadFile=File(...),
    target_colum:str=Form(...),
    task_type:Literal['Classification','Regression']=Form(...),
    time_budget_seconds:int=Form(...,gt=0,le=3600)
    ):
    return{"job_id:12345","status:PENDING"}
