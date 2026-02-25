from pathlib import Path
import json
from datetime import datetime
import joblib
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import pandas as pd

from .preprocess_utils import (
    load_data, time_split,
    NUMERIC_COLS, CAT_COLS, DROP_COLS,
    fit_cat_encoders, encode_cats,
)

DATA_PATH = Path("data/processed/transactions_features.csv")
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True, parents=True)

def main():
    df = load_data(DATA_PATH)
    df_train, df_test = time_split(df)

    df_train = df_train.drop(columns=DROP_COLS)

    encoders = fit_cat_encoders(df_train)
    cat_encoded = encode_cats(df_train, encoders)
    for col in CAT_COLS:
        df_train[f"{col}_idx"] = cat_encoded[col]

    if_features = NUMERIC_COLS + [f"{c}_idx" for c in CAT_COLS]

    scaler = StandardScaler()
    X_train = scaler.fit_transform(df_train[if_features])

    model = IsolationForest(
        n_estimators=200,
        contamination=0.01,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train)

    joblib.dump(model, MODEL_DIR / "isolation_forest.pkl")
    joblib.dump(scaler, MODEL_DIR / "scaler_if.pkl")

    metadata = {
        "trained_at": datetime.utcnow().isoformat(),
        "if_features": if_features,
        "numeric_cols": NUMERIC_COLS,
        "cat_cols": CAT_COLS,
    }
    with open(MODEL_DIR / "model_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print("Isolation Forest trained and saved.")

if __name__ == "__main__":
    main()