
# Automated MLOps Pipeline — Customer Churn Prediction

An end-to-end MLOps project that automates model training, data drift monitoring, model evaluation, versioning, and cloud deployment.

The system uses an XGBoost classifier to predict telecom customer churn and GitHub Actions to automate the retraining workflow.

## Project Overview

This project demonstrates how an ML model can be maintained throughout its lifecycle without manually performing every step.

When the retraining workflow runs, it:
1. Checks incoming data for drift.
2. Triggers model retraining when drift is detected.
3. Tracks experiments and metrics using MLflow.
4. Evaluates the candidate model against the production model.
5. Promotes the candidate only if it meets the required performance improvement.
6. Saves model artifacts and version information.
7. Triggers Render deployment only when a candidate is promoted.

A weaker candidate is rejected, protecting the existing production model.

## Architecture

```text
       Incoming Customer Data
                 |
                 v
        Data Validation
                 |
                 v
       Data Drift Detection
                 |
          Drift Detected?
            /       \
          No         Yes
          |           |
          |           v
          |      Model Retraining
          |           |
          |           v
          |      MLflow Tracking
          |           |
          |           v
          |      Model Evaluation
          |           |
          |           v
          |      Performance Gate
          |           |
          |       Better Model?
          |        /       \
          |       No       Yes
          |       |         |
          |       v         v
          |    Reject    Promote Model
          |                 |
          |                 v
          |           Save Version
          |                 |
          |                 v
          |          Render Deployment
          |                 |
          +-----------------+
                            |
                            v
                     FastAPI Prediction
```

## Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python 3.11 |
| Machine learning | XGBoost, Scikit-learn |
| Experiment tracking | MLflow |
| Drift monitoring | Evidently |
| API | FastAPI |
| API testing | Pytest |
| Containerization | Docker |
| CI/CD automation | GitHub Actions |
| Cloud deployment | Render |
| Version control | Git and GitHub |

## Main Features

- Automated model training and retraining.
- Data drift detection and HTML reports.
- MLflow experiment and metric tracking.
- Candidate-versus-production model comparison.
- PR-AUC-based model promotion gate.
- Production model versioning and rollback.
- FastAPI prediction endpoint.
- Docker-based deployment.
- Scheduled GitHub Actions workflow.
- Conditional Render deployment after model promotion.

## Live Application

- **API:** https://customer-churn-mlops-a436.onrender.com
- **Swagger documentation:** https://customer-churn-mlops-a436.onrender.com/docs
- **Health check:** https://customer-churn-mlops-a436.onrender.com/health

## Local Setup

Clone the repository:

```bash
git clone https://github.com/ThummalacherlaNagarjuna/customer-churn-mlops.git
cd customer-churn-mlops
```

Create and activate a virtual environment on Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run Model Training

Start the MLflow server:

```bash
mlflow server --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

In another terminal:

```bash
python -m scripts.run_training
```

MLflow dashboard:

http://127.0.0.1:5000

## Run Automated Retraining

```bash
python -m scripts.run_retraining
```

The pipeline checks for drift, trains a candidate when required, and evaluates it against the production model.

The candidate is promoted only when it meets the configured PR-AUC improvement threshold.

## Run the API

```bash
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Swagger API:

http://127.0.0.1:8000/docs

Health endpoint:

http://127.0.0.1:8000/health

## Run with Docker

```bash
docker compose up --build -d
```

API:

http://localhost:8000/docs

Stop the container:

```bash
docker compose down
```

## Run Tests

```bash
pytest -q
```

## Monitoring

Drift reports are generated under:

```text
monitoring/reports/
```

The system monitors incoming feature distributions and uses drift detection as a retraining signal.

Drift alone does not guarantee that a model should be deployed. The candidate must pass the model quality gate.

## Model Versioning and Rollback

The project maintains production model files and version metadata under:

```text
models/
├── production/
│   ├── model.joblib
│   ├── model.json
│   └── version.json
└── candidate/
```

A candidate that fails the quality gate is rejected. The existing production model remains active.

## GitHub Actions Automation

The retraining workflow can run manually or on a weekly schedule.

Workflow file:

```text
.github/workflows/retrain.yml
```

The workflow handles dependency installation, retraining, model promotion, artifact storage, and conditional Render deployment.

Configure the GitHub repository secret:

```text
RENDER_DEPLOY_HOOK_URL
```

This secret contains the Render deployment hook URL and must never be committed to the repository.

## Project Objective

The main objective is to demonstrate an automated machine learning lifecycle in which data monitoring, model retraining, evaluation, versioning, and deployment are connected into a repeatable workflow.

The system prioritizes model quality and production stability over blindly deploying every newly trained model.

## Author

**Nagarjuna**

GitHub: https://github.com/ThummalacherlaNagarjuna
