import pandas as pd
from pathlib import Path

DATA_DIR = Path("data")
REFERENCE_DIR = DATA_DIR / "reference"

def create_synthetic_sanctions_list() -> pd.DataFrame:
    data = [
        {"name": "John Doe", "country": "CountryX", "list_type": "OFAC"},
        {"name": "Acme Trading Ltd", "country": "CountryY", "list_type": "EU"},
        {"name": "Global Holdings Inc", "country": "CountryZ", "list_type": "UN"},
    ]
    df = pd.DataFrame(data)
    print(f"Created synthetic sanctions list with {len(df)} entries")
    return df

def save_sanctions(df: pd.DataFrame) -> None:
    REFERENCE_DIR.mkdir(parents=True, exist_ok=True)
    out_path = REFERENCE_DIR / "sanctions_list.csv"
    df.to_csv(out_path, index=False)
    print(f"Saved sanctions list to: {out_path}")

def main():
    df = create_synthetic_sanctions_list()
    save_sanctions(df)

if __name__ == "__main__":
    main()