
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

    if not reference_path.exists():
        raise FileNotFoundError(
            f"Reference data missing: {reference_path}"
        )

    if not current_path.exists():
        raise FileNotFoundError(
            f"Incoming data missing: {current_path}"
        )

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

    report = Report(
        metrics=[DataDriftPreset()]
    )

    snapshot = report.run(
        reference_data=reference,
        current_data=current
    )

    # Read individual feature drift results.
    results = snapshot.dict().get("metrics", [])

    drifted_columns = []

    for metric in results:
        config = metric.get("config", {})
        metric_type = config.get("type", "")

        if not metric_type.endswith(":ValueDrift"):
            continue

        value = metric.get("value")
        threshold = config.get("threshold", 0.1)
        column = config.get("column")

        if (
            isinstance(value, (int, float))
            and value > threshold
        ):
            drifted_columns.append({
                "column": column,
                "drift_value": float(value),
                "threshold": float(threshold)
            })

    REPORT.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    snapshot.save_html(str(REPORT))

    drift_detected = len(drifted_columns) > 0

    print("Drift detected:", drift_detected)
    print("Drifted columns:", drifted_columns)
    print("Drift report saved:", REPORT)

    return {
        "drift_detected": drift_detected,
        "drifted_columns": drifted_columns,
        "report_path": str(REPORT)
    }


if __name__ == "__main__":
    run_drift_check()
