from pathlib import Path

from evidently import Report
from evidently.presets import DataDriftPreset

from src.data_validation import validate_data


REFERENCE = Path("data/reference/reference_data.csv")
CURRENT = Path("data/raw/incoming_churn.csv")
REPORT = Path("monitoring/reports/drift_report.html")


def run_drift_check(
    reference_path=REFERENCE,
    current_path=CURRENT
):
    reference_path = Path(reference_path)
    current_path = Path(current_path)

    # Check input files.
    if not reference_path.exists():
        raise FileNotFoundError(
            f"Reference data missing: {reference_path}"
        )

    if not current_path.exists():
        raise FileNotFoundError(
            f"Incoming data missing: {current_path}"
        )

    # Load and validate datasets.
    reference = validate_data(reference_path)
    current = validate_data(current_path)

    # Compare input features only.
    ignored = ["customerID", "Churn"]

    reference = reference.drop(
        columns=ignored,
        errors="ignore"
    )

    current = current.drop(
        columns=ignored,
        errors="ignore"
    )

    # Run Evidently data drift report.
    report = Report(
        metrics=[
            DataDriftPreset()
        ]
    )

    snapshot = report.run(
        reference_data=reference,
        current_data=current
    )

    # Extract Evidently results.
    results = snapshot.dict().get("metrics", [])

    drifted_columns = []

    for metric in results:
        config = metric.get("config", {})
        value = metric.get("value", {})

        # Evidently may return the value as a dictionary.
        if not isinstance(value, dict):
            value = {"value": value}

        metric_type = (
            config.get("type", "")
            or metric.get("metric_name", "")
        )

        column = (
            config.get("column")
            or value.get("column")
        )

        # Get drift score and threshold.
        drift_score = value.get(
            "drift_score",
            value.get("value")
        )

        threshold = config.get(
            "threshold",
            value.get("threshold", 0.1)
        )

        # Determine whether drift was detected.
        drift_detected = value.get(
            "drift_detected"
        )

        if drift_detected is None:
            if (
                isinstance(drift_score, (int, float))
                and isinstance(threshold, (int, float))
            ):
                drift_detected = (
                    drift_score > threshold
                )
            else:
                drift_detected = False

        # Keep only feature-level drift results.
        is_feature_drift = (
            "ValueDrift" in metric_type
            or "ValueDrift" in str(
                metric.get("metric_name", "")
            )
        )

        if (
            is_feature_drift
            and column
            and drift_detected
        ):
            drifted_columns.append({
                "column": column,
                "drift_value": (
                    float(drift_score)
                    if isinstance(
                        drift_score,
                        (int, float)
                    )
                    else None
                ),
                "threshold": (
                    float(threshold)
                    if isinstance(
                        threshold,
                        (int, float)
                    )
                    else None
                )
            })

    # Save HTML report.
    REPORT.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    snapshot.save_html(
        str(REPORT)
    )

    drift_detected = (
        len(drifted_columns) > 0
    )

    print("\n========== DRIFT RESULTS ==========")
    print("Drift detected:", drift_detected)
    print("Drifted columns:", drifted_columns)
    print("Report saved:", REPORT)
    print("=================================\n")

    return {
        "drift_detected": drift_detected,
        "drifted_columns": drifted_columns,
        "report_path": str(REPORT)
    }


if __name__ == "__main__":
    run_drift_check()