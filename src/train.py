import json
from pathlib import Path
import joblib
import mlflow
import mlflow.sklearn
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from src.data_validation import validate_data
from src.preprocessing import split_features_target, build_preprocessor
from src.evaluate import calculate_metrics

def train(data_path="data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv",
          output_path="models/candidate/model.joblib",
          tracking_uri="http://127.0.0.1:5000",
          experiment_name="customer-churn"):
    df = validate_data(data_path)
    X, y, numeric, categorical = split_features_target(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    pipeline = Pipeline([
        ("preprocessor", build_preprocessor(numeric, categorical)),
        ("model", XGBClassifier(
            n_estimators=250, max_depth=4, learning_rate=0.05,
            subsample=0.9, colsample_bytree=0.9, eval_metric="logloss",
            random_state=42, n_jobs=4
        ))
    ])
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    with mlflow.start_run() as run:
        pipeline.fit(X_train, y_train)
        probabilities = pipeline.predict_proba(X_test)[:, 1]
        metrics = calculate_metrics(y_test, probabilities)
        mlflow.log_params({
            "algorithm": "XGBClassifier", "n_estimators": 250,
            "max_depth": 4, "learning_rate": 0.05, "test_size": 0.2
        })
        mlflow.log_metrics(metrics)
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipeline, output)
        mlflow.log_artifact(str(output))
        metadata = {"metrics": metrics, "run_id": run.info.run_id,
                    "rows": int(len(df)), "features": list(X.columns)}
        output.with_suffix(".json").write_text(json.dumps(metadata, indent=2))
        print("Metrics:", json.dumps(metrics, indent=2))
        print("Candidate saved to:", output)
        return metadata

if __name__ == "__main__":
    train()
