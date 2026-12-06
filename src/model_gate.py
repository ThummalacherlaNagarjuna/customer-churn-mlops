
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path


def promote_if_better(
    candidate_metrics_path="models/candidate/model.json",
    production_metrics_path="models/production/model.json",
    candidate_model_path="models/candidate/model.joblib",
    production_model_path="models/production/model.joblib",
    minimum_improvement=0.01,
):
    candidate_json = Path(candidate_metrics_path)
    candidate_model = Path(candidate_model_path)

    if not candidate_json.exists():
        raise FileNotFoundError(candidate_json)

    if not candidate_model.exists():
        raise FileNotFoundError(candidate_model)

    candidate = json.loads(
        candidate_json.read_text()
    )

    candidate_metrics = candidate["metrics"]

    production_json = Path(production_metrics_path)
    production_model = Path(production_model_path)

    if not production_json.exists():
        better = True
        reason = "No production model exists. Promoting initial model."

    else:
        production = json.loads(
            production_json.read_text()
        )

        production_metrics = production["metrics"]

        better = (
            candidate_metrics["pr_auc"]
            >= production_metrics["pr_auc"]
            + minimum_improvement
        )

        reason = (
            f"Candidate PR-AUC="
            f"{candidate_metrics['pr_auc']:.4f}; "
            f"production PR-AUC="
            f"{production_metrics['pr_auc']:.4f}; "
            f"required improvement="
            f"{minimum_improvement:.4f}"
        )

    if not better:
        print("REJECTED:", reason)
        return False

    # Create a unique version ID from the MLflow run.
    version_id = candidate.get("run_id")

    if not version_id:
        version_id = datetime.now(
            timezone.utc
        ).strftime("model-%Y%m%d-%H%M%S")

    version_dir = Path("models/versions") / version_id
    version_dir.mkdir(parents=True, exist_ok=True)

    # Save an immutable copy of this approved model.
    shutil.copy2(
        candidate_model,
        version_dir / "model.joblib"
    )

    shutil.copy2(
        candidate_json,
        version_dir / "model.json"
    )

    # Update the current production model.
    production_model.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    shutil.copy2(
        candidate_model,
        production_model
    )

    shutil.copy2(
        candidate_json,
        production_json
    )

    # Record which version is currently in production.
    version_info = {
        "version": version_id,
        "pr_auc": candidate_metrics["pr_auc"],
        "promoted_at": datetime.now(
            timezone.utc
        ).isoformat(),
    }

    version_pointer = production_model.parent / "version.json"

    version_pointer.write_text(
        json.dumps(version_info, indent=2)
    )

    print("PROMOTED:", reason)
    print("Production model version:", version_id)
    print("Version saved to:", version_dir)

    return True
