import pandas as pd
import numpy as np
from pathlib import Path

# -----------------------------------------
# RAW NUMERIC FEATURES (from dataset)
# -----------------------------------------
RAW_NUMERIC_COLS = [
    "amount",
    "balance_before",
    "balance_after",
    "age",
    "hour",
    "day_of_week",
    "avg_amount_7d",
    "tx_count_24h",
]

# -----------------------------------------
# DERIVED FEATURES USED DURING TRAINING
# -----------------------------------------
DERIVED_NUMERIC_COLS = [
    "log_amount",
    "amount_deviation"
]

# -----------------------------------------
# FINAL NUMERIC COLS USED IN TRAINING (10 total)
# -----------------------------------------
NUMERIC_COLS = RAW_NUMERIC_COLS + DERIVED_NUMERIC_COLS

# -----------------------------------------
# CATEGORICAL FEATURES
# -----------------------------------------
CAT_COLS = [
    "tx_type",
    "country",
    "risk_rating",
]

# -----------------------------------------
# COLUMNS TO DROP BEFORE TRAINING
# -----------------------------------------
DROP_COLS = [
    "customer_id",
    "timestamp",
]

# -----------------------------------------
# Load data
# -----------------------------------------
def load_data(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)

# -----------------------------------------
# Time-based split
# -----------------------------------------
def time_split(df: pd.DataFrame, split_ratio=0.8):
    split_idx = int(len(df) * split_ratio)
    return df.iloc[:split_idx], df.iloc[split_idx:]

# -----------------------------------------
# Load categorical encoders
# -----------------------------------------
def load_cat_encoders():
    import json
    enc_path = Path("models/cat_encoders.json")
    with open(enc_path) as f:
        enc = json.load(f)
    return enc

# -----------------------------------------
# Encode categorical columns
# -----------------------------------------
def encode_cats(df, CAT_ENCODERS):
    encoded = {}
    for col in CAT_COLS:
        mapping = CAT_ENCODERS[col]

        # Map unknown categories to 0 (safe fallback)
        encoded[col] = df[col].apply(lambda x: mapping.get(x, 0))

    return encoded


# -----------------------------------------
# Fit numeric scaler for AE
# -----------------------------------------
def fit_scaler(df: pd.DataFrame):
    from sklearn.preprocessing import StandardScaler

    df = df.copy()

    # Derived features (must match training)
    df["log_amount"] = np.log1p(df["amount"])
    df["amount_deviation"] = df["amount"] - df["avg_amount_7d"]

    scaler = StandardScaler()
    X_num = scaler.fit_transform(df[NUMERIC_COLS])

    return scaler, X_num
