
# MLOps System Architecture

```mermaid
flowchart TD
    A[Incoming Customer Data] --> B[Data Validation]
    B --> C[Drift Detection - Evidently]
    C --> D{Drift Detected?}

    D -->|No| E[Keep Production Model]
    D -->|Yes| F[Automated Retraining]

    F --> G[MLflow Experiment Tracking]
    G --> H[Candidate Model Evaluation]
    H --> I{PR-AUC Quality Gate}

    I -->|Rejected| E
    I -->|Approved| J[Model Versioning]
    J --> K[GitHub Actions]
    K --> L[Render Deployment]

    E --> M[Production FastAPI]
    L --> M
    M --> N[Customer Churn Prediction]
```
