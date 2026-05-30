import os
import pandas as pd
import mlflow
from celery_app import celery_app
from ydata_profiling import ProfileReport
from flaml import AutoML
import json 
import pickle
from sklearn.pipeline import Pipeline
import matplotlib.pyplot as plt
import shap
from sklearn.inspection import permutation_importance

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
            return {"job_id": job_id, "status": ""
            "FAILED", "error": f"Model training failed: {str(e)}"}
        
        # ---------------------------------------------------------
        # NEW PHASE 5 CODE: ARTIFACT GENERATION
        # ---------------------------------------------------------
        
        # 5. Extract Best Results for MLflow
        best_model_name = automl.best_estimator
        best_loss = automl.best_loss
        mlflow.log_metric("best_cv_loss", best_loss)
        mlflow.log_param("best_estimator", best_model_name)

        
        # 6. Generate Leaderboard (Requirement 8)
        print("[WORKER] Generating Leaderboard...")
        leaderboard_data = []
        log_file_path = os.path.join(job_output_dir, "flaml_training.log")
        
        with open(log_file_path, "r") as f:
            for line_num, line in enumerate(f):
                record = json.loads(line)
                if "validation_loss" not in record:
                    continue
                
                # Convert loss back to accuracy if classification
                if task_type == "classification":
                    cv_score = 1.0 - record["validation_loss"]
                else:
                    cv_score = record["validation_loss"] # R2 is logged directly
                    
                leaderboard_data.append({
                    "model_id": f"{record['learner']}_{line_num}",
                    "model_type": record["learner"],
                    "mean_cv_score": cv_score,
                    "metric": "accuracy" if task_type == "classification" else "r2"
                })
                
        leaderboard_df = pd.DataFrame(leaderboard_data)
        # Sort by score: Descending for accuracy, Ascending for R2/Loss
        ascending_sort = False if task_type == "classification" else True
        leaderboard_df.sort_values(by="mean_cv_score", ascending=ascending_sort, inplace=True)
        leaderboard_df.to_csv(os.path.join(job_output_dir, "leaderboard.csv"), index=False)
        
        # 7. Serialize the Best Model Pipeline (Requirement 9)
        print("[WORKER] Serializing Best Model...")
        model_pipeline = Pipeline(steps=[
            ('automl_engine', automl)
        ])
        
        model_path = os.path.join(job_output_dir, "best_model.pkl")
        with open(model_path, "wb") as f:
            pickle.dump(model_pipeline, f)
            
        mlflow.log_artifact(model_path) # Send a copy to the Logbook
        # ---------------------------------------------------------
        # NEW PHASE 5 CODE: AI EXPLAINABILITY & HTML REPORT
        # ---------------------------------------------------------
        
      # 8. Feature Importance Plot (Requirement 10)
        print("[WORKER] Generating Feature Importance...")
        try:
            plt.figure(figsize=(10, 6))
            
            # Universal approach using Permutation Importance (Works on Ensembles)
            result = permutation_importance(automl, X, y, n_repeats=5, random_state=42)
            
            importance_df = pd.DataFrame({'Feature': X.columns, 'Importance': result.importances_mean})
            importance_df = importance_df.sort_values(by='Importance', ascending=True)
            
            plt.barh(importance_df['Feature'], importance_df['Importance'], color='steelblue')
            plt.title("Global Feature Importance (Permutation)")
            plt.xlabel("Importance Score")
            plt.tight_layout()
            
            fi_path = os.path.join(job_output_dir, "feature_importance.png")
            plt.savefig(fi_path)
            plt.close()
            mlflow.log_artifact(fi_path)
        except Exception as e:
            print(f"[WORKER] Warning - Could not generate Feature Importance: {e}")

        # 9. SHAP Summary Plot (Requirement 11)
        print("[WORKER] Generating SHAP Summary...")
        try:
            plt.figure(figsize=(10, 6))
            
            try:
                # Try the fast TreeExplainer first (If FLAML picked a single tree)
                explainer = shap.TreeExplainer(automl.model.estimator)
                shap_values = explainer.shap_values(X)
            except AttributeError:
                # Fallback for Ensembles (Stacking/Voting)
                print("[WORKER] Using model-agnostic SHAP explainer for ensemble...")
                background = shap.sample(X, 10) if len(X) > 10 else X
                
                # --- NEW BUFFER FUNCTION ---
                def safe_predict(data):
                    import pandas as pd
                    # SHAP sometimes strips column names. We put them back.
                    if not isinstance(data, pd.DataFrame):
                        data = pd.DataFrame(data, columns=X.columns)
                    return automl.predict(data)
                # ---------------------------
                
                # Pass the buffer function to SHAP instead of the raw model
                explainer = shap.KernelExplainer(safe_predict, background)
                shap_values = explainer.shap_values(X)
                
            if isinstance(shap_values, list) and len(shap_values) >= 2:
                shap.summary_plot(shap_values[1], X, show=False)
            else:
                shap.summary_plot(shap_values, X, show=False)
                
            shap_path = os.path.join(job_output_dir, "shap_summary.png")
            plt.savefig(shap_path, bbox_inches="tight")
            plt.close()
            mlflow.log_artifact(shap_path)
        except Exception as e:
            print(f"[WORKER] Warning - Could not generate SHAP plot: {e}")

        # 10. Summary Report HTML (Requirement 12)
        print("[WORKER] Generating Summary HTML...")
        final_score = 1.0 - best_loss if task_type == "classification" else best_loss
        
        html_content = f"""
        <html>
        <head>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 40px; line-height: 1.6; color: #333; }}
                h1, h2, h3 {{ color: #2C3E50; }}
                img {{ max-width: 800px; border: 1px solid #ddd; border-radius: 4px; padding: 5px; }}
                hr {{ border: 0; height: 1px; background: #eee; margin: 30px 0; }}
            </style>
        </head>
        <body>
            <h1>AutoML Executive Summary</h1>
            <h2>Job Tracking ID: {job_id}</h2>
            <p><strong>Status:</strong> <span style="color: green;">SUCCESS</span></p>
            <p><strong>Winning Algorithm:</strong> {best_model_name}</p>
            <p><strong>Mean Cross-Validation Score ({'Accuracy' if task_type == 'classification' else 'R2'}):</strong> {final_score:.4f}</p>
            
            <hr>
            <h3>1. Data Profiling</h3>
            <p>A comprehensive statistical analysis of the uploaded dataset has been generated.</p>
            <p><a href="data_profile.html" target="_blank">Open Full Data Profile Report</a></p>
            
            <hr>
            <h3>2. Global Feature Importance</h3>
            <p>This chart displays the features that had the most significant overall impact on the model's decision-making process across the entire dataset.</p>
            <img src="feature_importance.png" alt="Feature Importance Chart">
            
            <hr>
            <h3>3. SHAP Summary (Local Explainability)</h3>
            <p>This chart provides an itemized breakdown of how individual feature values (high vs. low) pushed predictions positively or negatively.</p>
            <img src="shap_summary.png" alt="SHAP Summary Chart">
            
            <hr>
            <h3>4. Experiment Leaderboard</h3>
            <p>A full ranking of all model architectures tested during the time budget.</p>
            <p><a href="leaderboard.csv" target="_blank">Download Leaderboard CSV</a></p>
        </body>
        </html>
        """
        
        html_path = os.path.join(job_output_dir, "summary_report.html")
        with open(html_path, "w") as f:
            f.write(html_content)
        mlflow.log_artifact(html_path)

        print(f"[WORKER] Job {job_id} complete. Best model: {best_model_name}")        
        return {
            "job_id": job_id,
            "status": "SUCCESS",
            "best_model_name": best_model_name,
            "best_score": best_loss,
            "mlflow_run_id": run.info.run_id
        }