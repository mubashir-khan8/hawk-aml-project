import pandas as pd
from pathlib import Path

DATA_DIR = Path("data")
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

def load_raw_transactions() -> pd.DataFrame:
    file_path = RAW_DIR / "transactions_paysim.csv"
    print(f"Loading raw transactions from: {file_path}")
    df = pd.read_csv(file_path)
    print(f"Loaded {len(df):,} rows")
    return df

def transform_transactions(df: pd.DataFrame) -> pd.DataFrame:
    # Standardize column names based on PaySim structure
    # Typical PaySim columns: step, type, amount, nameOrig, oldbalanceOrg, newbalanceOrig, nameDest, oldbalanceDest, newbalanceDest, isFraud, isFlaggedFraud

    df = df.rename(columns={
        "nameOrig": "customer_id",
        "oldbalanceOrg": "balance_before",
        "newbalanceOrig": "balance_after",
        "amount": "amount",
        "type": "tx_type"
    })

    # Create a synthetic transaction_id if not present
    if "transaction_id" not in df.columns:
        df["transaction_id"] = df.index.astype(str)

    # Create a timestamp from 'step' (PaySim uses hours)
    if "timestamp" not in df.columns and "step" in df.columns:
        df["timestamp"] = pd.to_datetime(df["step"], unit="h", origin="2020-01-01")

    # Optional: map tx_type to a normalized set if needed
    # e.g., CASH_OUT, TRANSFER, PAYMENT, CASH_IN, DEBIT

    # Keep only the core columns we care about for now
    required_cols = [
        "transaction_id",
        "customer_id",
        "amount",
        "balance_before",
        "balance_after",
        "tx_type",
        "timestamp"
    ]

    # Some rows may be missing these columns; filter safely
    df = df[required_cols]

    return df

def save_processed_transactions(df: pd.DataFrame) -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PROCESSED_DIR / "transactions_clean.csv"
    df.to_csv(out_path, index=False)
    print(f"Saved cleaned transactions to: {out_path}")

def main():
    df_raw = load_raw_transactions()
    df_clean = transform_transactions(df_raw)
    save_processed_transactions(df_clean)

if __name__ == "__main__":
    main()