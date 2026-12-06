
import json
import shutil
from pathlib import Path
from datetime import datetime, timezone


VERSIONS_DIR = Path("models/versions")
PRODUCTION_DIR = Path("models/production")


def list_versions():
    """List only valid saved model versions."""

    valid_versions = []

    for version_dir in VERSIONS_DIR.iterdir():
        if not version_dir.is_dir():
            continue

        model_path = version_dir / "model.joblib"
        metrics_path = version_dir / "model.json"

        if not model_path.exists() or not metrics_path.exists():
            continue

        try:
            if model_path.stat().st_size <= 100:
                continue

            metadata = json.loads(metrics_path.read_text())

            if "metrics" not in metadata:
                continue

            valid_versions.append(version_dir.name)

        except (json.JSONDecodeError, OSError):
            continue

    return valid_versions


def rollback_model(version_id):
    """Restore a valid saved version to production."""

    version_dir = VERSIONS_DIR / version_id

    if not version_dir.is_dir():
        raise ValueError("Requested model version does not exist.")

    model_path = version_dir / "model.joblib"
    metrics_path = version_dir / "model.json"

    if not model_path.exists() or not metrics_path.exists():
        raise ValueError("Model version is incomplete.")

    if model_path.stat().st_size <= 100:
        raise ValueError("Model file is too small or invalid.")

    metadata = json.loads(metrics_path.read_text())
    metrics = metadata.get("metrics")

    if not isinstance(metrics, dict) or "pr_auc" not in metrics:
        raise ValueError("Model metrics are invalid.")

    PRODUCTION_DIR.mkdir(parents=True, exist_ok=True)

    # Restore the selected model.
    shutil.copy2(model_path, PRODUCTION_DIR / "model.joblib")
    shutil.copy2(metrics_path, PRODUCTION_DIR / "model.json")

    version_info = {
        "version": version_id,
        "pr_auc": metrics["pr_auc"],
        "rolled_back_at": datetime.now(timezone.utc).isoformat(),
    }

    (PRODUCTION_DIR / "version.json").write_text(
        json.dumps(version_info, indent=2)
    )

    print("ROLLBACK SUCCESSFUL")
    print("Restored version:", version_id)
    print("Production PR-AUC:", metrics["pr_auc"])


if __name__ == "__main__":
    versions = list_versions()

    print("Available valid versions:")

    for version in versions:
        print("-", version)

    if not versions:
        print("No valid model versions found.")
