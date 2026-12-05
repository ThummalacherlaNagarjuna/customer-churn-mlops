import json
import shutil
from pathlib import Path

def promote_if_better(candidate_metrics_path="models/candidate/model.json",
                      production_metrics_path="models/production/model.json",
                      candidate_model_path="models/candidate/model.joblib",
                      production_model_path="models/production/model.joblib",
                      minimum_improvement=0.01):
    candidate_json = Path(candidate_metrics_path)
    if not candidate_json.exists():
        raise FileNotFoundError(candidate_json)
    candidate = json.loads(candidate_json.read_text())["metrics"]
    production_json = Path(production_metrics_path)
    if not production_json.exists():
        better = True  # First model becomes the initial production model.
        reason = "No production model exists; promoting initial model."
    else:
        production = json.loads(production_json.read_text())["metrics"]
        better = candidate["pr_auc"] >= production["pr_auc"] + minimum_improvement
        reason = (f"Candidate PR-AUC={candidate['pr_auc']:.4f}; "
                  f"production PR-AUC={production['pr_auc']:.4f}; "
                  f"required improvement={minimum_improvement:.4f}")
    if better:
        Path(production_model_path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(candidate_model_path, production_model_path)
        shutil.copy2(candidate_json, production_json)
        print("PROMOTED:", reason)
        return True
    print("REJECTED:", reason)
    return False
