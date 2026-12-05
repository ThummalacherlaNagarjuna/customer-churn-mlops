import pandas as pd
import pytest
from src.data_validation import validate_data

def test_rejects_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        validate_data(tmp_path / "missing.csv")

def test_rejects_missing_required_column(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"customerID": ["1"], "Churn": ["No"]}).to_csv(path, index=False)
    with pytest.raises(ValueError):
        validate_data(path)
