# Automated MLOps Pipeline — Customer Churn

An educational end-to-end MLOps project. It validates incoming telecom customer data, trains an XGBoost model, tracks experiments in MLflow, compares a candidate model with the current production model, serves predictions with FastAPI, and checks data drift.

## Important
- This is a local development starter, not a production-hardened service.
- The included GitHub Actions workflow demonstrates scheduled retraining. A GitHub-hosted runner does not automatically have access to your laptop's data or local model files. Real deployment needs a model registry/artifact store and a deployment target with credentials.
- Drift is a signal to investigate/retrain, not proof that model performance has fallen. A labelled, recent dataset is needed to measure real performance.
- Never deploy solely because drift was detected. Always run validation and the model quality gate.

## Setup (Windows PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```
Download `WA_Fn-UseC_-Telco-Customer-Churn.csv` from:
https://www.kaggle.com/datasets/blastchar/telco-customer-churn
Place it in `data/raw/`.

## First local run
Terminal 1:
```powershell
mlflow server --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```
Terminal 2:
```powershell
python scripts/run_training.py
```
Open http://127.0.0.1:5000 to inspect experiments.

The first successful model is promoted to `models/production/model.joblib`. Subsequent runs are promoted only if PR-AUC improves by the configured minimum.

## Start the API
```powershell
uvicorn app.main:app --reload
```
Open http://127.0.0.1:8000/docs.

## Start dashboard
```powershell
streamlit run app/dashboard.py
```

## Simulate incoming data and check drift
```powershell
python scripts/simulate_new_data.py
python monitoring/drift_check.py
```
The drift script writes an HTML report under `monitoring/reports/`. It does not silently deploy a model.

## Tests
```powershell
pytest -q
```

## Main flow
Incoming CSV -> validation -> preprocessing/training -> MLflow tracking -> evaluation -> quality gate -> production model -> FastAPI.
