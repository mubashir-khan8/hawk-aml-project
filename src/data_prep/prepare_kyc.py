import pandas as pd
from faker import Faker
from pathlib import Path

DATA_DIR = Path("data")
PROCESSED_DIR = DATA_DIR / "processed"
REFERENCE_DIR = DATA_DIR / "reference"

fake = Faker()

def load_customers_from_transactions() -> pd.DataFrame:
    tx_path = PROCESSED_DIR / "transactions_clean.csv"
    print(f"Loading cleaned transactions from: {tx_path}")
    df_tx = pd.read_csv(tx_path)
    customers = df_tx["customer_id"].dropna().unique()
    print(f"Found {len(customers):,} unique customers")
    return pd.DataFrame({"customer_id": customers})

def generate_kyc(customers_df: pd.DataFrame) -> pd.DataFrame:
    profiles = []
    for cid in customers_df["customer_id"]:
        profiles.append({
            "customer_id": cid,
            "name": fake.name(),
            "country": fake.country(),
            "age": fake.random_int(min=18, max=80),
            "risk_rating": fake.random_element(elements=["Low", "Medium", "High"]),
            "occupation": fake.job(),
            "account_open_date": fake.date_between(start_date="-10y", end_date="today")
        })
    df_kyc = pd.DataFrame(profiles)
    print(f"Generated {len(df_kyc):,} KYC profiles")
    return df_kyc

def save_kyc(df_kyc: pd.DataFrame) -> None:
    REFERENCE_DIR.mkdir(parents=True, exist_ok=True)
    out_path = REFERENCE_DIR / "kyc_profiles.csv"
    df_kyc.to_csv(out_path, index=False)
    print(f"Saved KYC profiles to: {out_path}")

def main():
    customers_df = load_customers_from_transactions()
    df_kyc = generate_kyc(customers_df)
    save_kyc(df_kyc)

if __name__ == "__main__":
    main()