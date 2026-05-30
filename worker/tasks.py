import os
import pandas as pd
import mlflow
from celery_app import celery_app

# Define where to save our outputs inside the container
OUTPUT_BASE_DIR = "/app/output"
os.makedirs(OUTPUT_BASE_DIR, exist_ok=True)

@celery_app.task(bind=True, name="process_automl_job")
def process_automl_job(self, job_id: str, file_path: str, target_column: str, task_type: str, time_budget: int):
    print(f"[WORKER] Starting ML Job: {job_id}")
    
    # 1. Create Job-Specific Output Directory
    job_output_dir = os.path.join(OUTPUT_BASE_DIR, job_id)
    os.makedirs(job_output_dir, exist_ok=True)
    
    # 2. Load the Dataset
    try:
        df = pd.read_csv(file_path)
        print(f"[WORKER] Data loaded. Shape: {df.shape}")
    except Exception as e:
        return {"job_id": job_id, "status": "FAILED", "error": f"Failed to read CSV: {str(e)}"}
        
    # 3. Initialize MLflow
    mlflow_uri = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
    mlflow.set_tracking_uri(mlflow_uri)
    
    experiment_name = f"automl-job-{job_id}"
    mlflow.set_experiment(experiment_name)
    
    # 4. Start a run and log initial parameters
    with mlflow.start_run(run_name="init_run") as run:
        mlflow.set_tag("job_id", job_id)
        mlflow.log_param("target_column", target_column)
        mlflow.log_param("task_type", task_type)
        mlflow.log_param("time_budget", time_budget)
        mlflow.log_metric("rows_processed", len(df))
        run_id = run.info.run_id

    print(f"[WORKER] MLflow tracking successful. Run ID: {run_id}")

    return {
        "job_id": job_id,
        "status": "SUCCESS",
        "message": "Data loaded and logged to MLflow successfully."
    }