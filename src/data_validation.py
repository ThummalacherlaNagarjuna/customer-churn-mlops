from pathlib import Path
import pandas as pd

TARGET = "Churn"
REQUIRED = {"customerID", TARGET, "TotalCharges"}

def validate_data(file_path):
    """Load and validate Telco churn CSV. Raises ValueError for invalid data."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    df = pd.read_csv(path)
    missing_columns = REQUIRED - set(df.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")
    if df.empty:
        raise ValueError("Dataset is empty")
    if df["customerID"].isna().any() or df["customerID"].duplicated().any():
        raise ValueError("customerID contains missing or duplicate values")
    if df[TARGET].isna().any() or not set(df[TARGET].unique()).issubset({"Yes", "No"}):
        raise ValueError("Churn must contain only Yes/No and no missing values")
    # Telco dataset contains blank TotalCharges for some new customers.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    if df["TotalCharges"].isna().any():
        df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())
    if (df["TotalCharges"] < 0).any():
        raise ValueError("TotalCharges cannot be negative")
    return df

if __name__ == "__main__":
    data = validate_data("data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv")
    print(f"Validation passed: {len(data)} rows, {len(data.columns)} columns")
