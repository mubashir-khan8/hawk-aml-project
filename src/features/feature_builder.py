import numpy as np
import pandas as pd
from pathlib import Path

DATA_DIR = Path("data")
PROCESSED_DIR = DATA_DIR / "processed"
REFERENCE_DIR = DATA_DIR / "reference"

def load_data():
    tx = pd.read_csv(PROCESSED_DIR / "transactions_clean.csv", parse_dates=["timestamp"])
    kyc = pd.read_csv(REFERENCE_DIR / "kyc_profiles.csv")
    return tx, kyc

def merge_kyc(tx, kyc):
    return tx.merge(kyc, on="customer_id", how="left")

def add_transaction_features(df):
    # Amount-based features
    df["log_amount"] = (df["amount"] + 1).apply(np.log)

    # Time-based features
    df["hour"] = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.dayofweek

    return df

def add_behavioral_features(df):
    # Sort by customer and timestamp
    df = df.sort_values(["customer_id", "timestamp"])

    # Set timestamp as index temporarily
    df = df.set_index("timestamp")

    # Rolling 7-day average amount per customer
    df["avg_amount_7d"] = (
        df.groupby("customer_id")["amount"]
        .rolling("7D")
        .mean()
        .reset_index(level=0, drop=True)
    )

    # Deviation from rolling average
    df["amount_deviation"] = df["amount"] - df["avg_amount_7d"]

    # Rolling 24-hour transaction count
    df["tx_count_24h"] = (
        df.groupby("customer_id")["amount"]
        .rolling("24H")
        .count()
        .reset_index(level=0, drop=True)
    )

    # Reset index back to normal
    df = df.reset_index()

    return df

def add_risk_features(df):
    # Convert risk rating to numeric
    risk_map = {"Low": 1, "Medium": 2, "High": 3}
    df["risk_score"] = df["risk_rating"].map(risk_map)

    return df

def save_features(df):
    out_path = PROCESSED_DIR / "transactions_features.csv"
    df.to_csv(out_path, index=False)
    print(f"Saved feature dataset to: {out_path}")

def main():
    tx, kyc = load_data()
    df = merge_kyc(tx, kyc)
    df = add_transaction_features(df)
    df = add_behavioral_features(df)
    df = add_risk_features(df)
    save_features(df)

if __name__ == "__main__":
    main()