from pathlib import Path
import joblib
import pandas as pd

MODEL_PATH = Path("models/production/model.joblib")

def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("No production model. Run scripts/run_training.py first.")
    return joblib.load(MODEL_PATH)

def predict_one(customer, model=None):
    model = model or load_model()
    frame = pd.DataFrame([customer])
    probability = float(model.predict_proba(frame)[0, 1])
    return {"churn_probability": probability,
            "prediction": "Yes" if probability >= 0.5 else "No"}
