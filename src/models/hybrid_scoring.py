from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import torch

from .preprocess_utils import (
    load_data, time_split,
    NUMERIC_COLS, CAT_COLS, DROP_COLS,
    load_cat_encoders, encode_cats,
)
from .train_autoencoder import EmbeddingAutoencoder

DATA_PATH = Path("data/processed/transactions_features.csv")
MODEL_DIR = Path("models")

def minmax(x):
    x = np.asarray(x)
    return (x - x.min()) / (x.max() - x.min() + 1e-9)

def main():
    df = load_data(DATA_PATH)
    _, df_test = time_split(df)

    # Keep customer_id for analysis
    cols_to_drop = [col for col in DROP_COLS if col != "customer_id"]
    df_test = df_test.drop(columns=cols_to_drop)

    encoders = load_cat_encoders()
    cat_encoded = encode_cats(df_test, encoders)

    scaler_if = joblib.load(MODEL_DIR / "scaler_if.pkl")
    scaler_ae = joblib.load(MODEL_DIR / "scaler_ae.pkl")
    model_if = joblib.load(MODEL_DIR / "isolation_forest.pkl")

    # IF scores
    df_if = df_test.copy()
    for col in CAT_COLS:
        df_if[f"{col}_idx"] = cat_encoded[col]
    if_features = NUMERIC_COLS + [f"{c}_idx" for c in CAT_COLS]
    X_if = scaler_if.transform(df_if[if_features])
    df_test["score_if"] = -model_if.decision_function(X_if)

    # AE scores
    X_num = scaler_ae.transform(df_test[NUMERIC_COLS])
    X_num_tensor = torch.tensor(X_num, dtype=torch.float32)
    X_cat = {col: torch.tensor(cat_encoded[col].values, dtype=torch.long) for col in CAT_COLS}
    cat_cardinalities = {col: len(encoders[col]) for col in CAT_COLS}
    model_ae = EmbeddingAutoencoder(len(NUMERIC_COLS), cat_cardinalities)
    model_ae.load_state_dict(torch.load(MODEL_DIR / "autoencoder.pt", map_location="cpu"))
    model_ae.eval()
    with torch.no_grad():
        recon = model_ae(X_num_tensor, X_cat).numpy()
    df_test["score_ae"] = np.mean((X_num - recon[:, :len(NUMERIC_COLS)]) ** 2, axis=1)

    # ---- NEW: Clip extreme AE scores to stabilize distribution ----
    scores_ae = df_test["score_ae"].values
    p99_9 = np.percentile(scores_ae, 99.9)
    df_test["score_ae"] = np.clip(scores_ae, None, p99_9)    

    df_test["score_if_norm"] = minmax(df_test["score_if"])
    df_test["score_ae_norm"] = minmax(df_test["score_ae"])

    df_test["rule_high_risk_rating"] = (df_test["risk_rating"] == "High").astype(int)
    df_test["rule_large_amount_vs_7d"] = (df_test["amount"] > df_test["avg_amount_7d"] * 10).astype(int)
    df_test["rule_high_velocity"] = (df_test["tx_count_24h"] > 5).astype(int)

    df_test["score_hybrid"] = (
        0.4 * df_test["score_if_norm"] +
        0.4 * df_test["score_ae_norm"] +
        0.1 * (df_test["risk_score"] / 3.0) +
        0.1 * (df_test["rule_high_risk_rating"] +
               df_test["rule_large_amount_vs_7d"] +
               df_test["rule_high_velocity"])
    )

    df_test.to_csv("data/processed/hybrid_scores.csv", index=False)
    print("Hybrid scores saved to data/processed/hybrid_scores.csv")

if __name__ == "__main__":
    main()