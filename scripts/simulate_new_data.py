from pathlib import Path
import pandas as pd

SOURCE = Path("data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv")
DEST = Path("data/raw/incoming_churn.csv")

def main():
    if not SOURCE.exists():
        raise FileNotFoundError(f"Download the dataset first: {SOURCE}")
    df = pd.read_csv(SOURCE)
    # Simulate a new weekly batch and a modest shift in monthly charges.
    batch = df.sample(frac=0.4, random_state=17).copy()
    batch["MonthlyCharges"] = (batch["MonthlyCharges"] * 1.15).clip(upper=150)
    DEST.parent.mkdir(parents=True, exist_ok=True)
    batch.to_csv(DEST, index=False)
    print(f"Created simulated incoming batch: {DEST} ({len(batch)} rows)")
    print("This is synthetic simulation data, not real weekly customer data.")

if __name__ == "__main__":
    main()
