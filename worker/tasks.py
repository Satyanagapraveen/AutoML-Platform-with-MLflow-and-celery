import os
import pandas as pd
import mlflow
from celery_app import celery_app
from ydata_profiling import ProfileReport
from flaml import AutoML

OUTPUT_BASE_DIR = "/app/output"
os.makedirs(OUTPUT_BASE_DIR, exist_ok=True)

@celery_app.task(bind=True, name="process_automl_job")
def process_automl_job(self, job_id: str, file_path: str, target_column: str, task_type: str, time_budget: int):
    print(f"[WORKER] Starting ML Job: {job_id}")
    
    job_output_dir = os.path.join(OUTPUT_BASE_DIR, job_id)
    os.makedirs(job_output_dir, exist_ok=True)
    
    # 1. Load Data
    try:
        df = pd.read_csv(file_path)
    except Exception as e:
        return {"job_id": job_id, "status": "FAILED", "error": f"Failed to read CSV: {str(e)}"}
        
    mlflow_uri = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
    mlflow.set_tracking_uri(mlflow_uri)
    mlflow.set_experiment(f"automl-job-{job_id}")
    
    with mlflow.start_run(run_name="flaml_automl_search") as run:
        mlflow.set_tag("job_id", job_id)
        mlflow.log_param("target_column", target_column)
        mlflow.log_param("task_type", task_type)
        mlflow.log_param("time_budget", time_budget)
        
        # 2. Generate Data Profile Report
        print("[WORKER] Generating Data Profile...")
        profile_path = os.path.join(job_output_dir, "data_profile.html")
        profile = ProfileReport(df, title=f"Data Profile: {job_id}", minimal=True)
        profile.to_file(profile_path)
        
        # 3. Prepare Data for ML
        if target_column not in df.columns:
            return {"job_id": job_id, "status": "FAILED", "error": f"Target column '{target_column}' not found."}
            
        y = df[target_column]
        X = df.drop(columns=[target_column])
        
        # 4. Configure and Run FLAML
        print("[WORKER] Starting FLAML AutoML Search...")
        automl = AutoML()
        
        flaml_settings = {
            "time_budget": time_budget,
            "metric": "accuracy" if task_type == "classification" else "r2",
            "task": task_type,
            "ensemble": True, 
            "log_file_name": os.path.join(job_output_dir, "flaml_training.log"),
            "seed": 42,
            "verbose": 0
        }
        
        try:
            automl.fit(X_train=X, y_train=y, **flaml_settings)
        except Exception as e:
            return {"job_id": job_id, "status": "FAILED", "error": f"Model training failed: {str(e)}"}
        
        # 5. Extract Best Results
        best_model_name = automl.best_estimator
        best_score = automl.best_loss  # Note: FLAML minimizes loss, even for accuracy metrics
        
        mlflow.log_metric("best_cv_loss", best_score)
        mlflow.log_param("best_estimator", best_model_name)
        
        print(f"[WORKER] Job {job_id} complete. Best model: {best_model_name}")
        
        return {
            "job_id": job_id,
            "status": "SUCCESS",
            "best_model_name": best_model_name,
            "best_score": best_score,
            "mlflow_run_id": run.info.run_id
        }