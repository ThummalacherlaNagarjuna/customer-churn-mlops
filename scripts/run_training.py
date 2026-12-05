from pathlib import Path
from pipeline.training_pipeline import run_training
from src.data_validation import validate_data

def main():
    data_path = Path("data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv")
    df = validate_data(data_path)
    Path("data/reference").mkdir(parents=True, exist_ok=True)
    df.to_csv("data/reference/reference_data.csv", index=False)
    print(run_training())

if __name__ == "__main__":
    main()
