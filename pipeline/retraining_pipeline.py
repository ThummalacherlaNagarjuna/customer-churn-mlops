
from pathlib import Path

from monitoring.drift_check import run_drift_check
from src.data_validation import validate_data
from src.train import train
from src.model_gate import (
    promote_if_better,
    register_initial_production,
)


def run_retraining(
    data_path="data/raw/incoming_churn.csv"
):
    data_path = Path(data_path)

    # Step 1: Register the existing production model.
    register_initial_production()

    # Step 2: Validate incoming data.
    validate_data(data_path)

    # Step 3: Check whether retraining is needed.
    drift_result = run_drift_check(
        current_path=data_path
    )

    if not drift_result["drift_detected"]:
        print("No significant drift. Retraining skipped.")

        return {
            "retraining_triggered": False,
            "drift": drift_result,
            "promoted": False
        }

    print("Drift detected. Starting retraining...")

    # Step 4: Train a candidate model.
    training_result = train(
        data_path=str(data_path)
    )

    # Step 5: Promote only if the candidate is better.
    promoted = promote_if_better()

    return {
        "retraining_triggered": True,
        "drift": drift_result,
        "training": training_result,
        "promoted": promoted
    }


if __name__ == "__main__":
    incoming = Path(
        "data/raw/incoming_churn.csv"
    )

    if not incoming.exists():
        raise FileNotFoundError(
            f"Incoming data missing: {incoming}"
        )

    print(run_retraining(str(incoming)))
