from pathlib import Path
import numpy as np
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

def main():
    df = load_data(DATA_PATH)
    _, df_test = time_split(df)
    df_test = df_test.drop(columns=DROP_COLS)

    encoders = load_cat_encoders()
    cat_encoded = encode_cats(df_test, encoders)

    scaler_if = joblib.load(MODEL_DIR / "scaler_if.pkl")
    scaler_ae = joblib.load(MODEL_DIR / "scaler_ae.pkl")

    # IF
    df_if = df_test.copy()
    for col in CAT_COLS:
        df_if[f"{col}_idx"] = cat_encoded[col]
    if_features = NUMERIC_COLS + [f"{c}_idx" for c in CAT_COLS]
    X_if = scaler_if.transform(df_if[if_features])
    model_if = joblib.load(MODEL_DIR / "isolation_forest.pkl")
    scores_if = -model_if.decision_function(X_if)

    # AE
    X_num = scaler_ae.transform(df_test[NUMERIC_COLS])
    X_num_tensor = torch.tensor(X_num, dtype=torch.float32)
    X_cat = {col: torch.tensor(cat_encoded[col].values, dtype=torch.long) for col in CAT_COLS}
    cat_cardinalities = {col: len(encoders[col]) for col in CAT_COLS}
    model_ae = EmbeddingAutoencoder(len(NUMERIC_COLS), cat_cardinalities)
    model_ae.load_state_dict(torch.load(MODEL_DIR / "autoencoder.pt", map_location="cpu"))
    model_ae.eval()
    with torch.no_grad():
        recon = model_ae(X_num_tensor, X_cat).numpy()
    scores_ae = np.mean((X_num - recon[:, :len(NUMERIC_COLS)]) ** 2, axis=1)

    # ---- NEW: Diagnostics for AE score distribution ----
    print("\nAE score diagnostics:")
    print("Min:", scores_ae.min())
    print("Max:", scores_ae.max())
    print("Mean:", scores_ae.mean())
    print("Std:", scores_ae.std())
    print("99th percentile:", np.percentile(scores_ae, 99))
    print("99.9th percentile:", np.percentile(scores_ae, 99.9))

    print("\nUnsupervised evaluation:")
    print(f"IF mean score: {scores_if.mean():.6f}, std: {scores_if.std():.6f}")
    print(f"AE mean score: {scores_ae.mean():.6f}, std: {scores_ae.std():.6f}")

    top_k = int(0.01 * len(scores_if))
    idx_if = np.argsort(scores_if)[-top_k:]
    idx_ae = np.argsort(scores_ae)[-top_k:]
    print(f"Top 1% IF anomalies: {len(idx_if)}")
    print(f"Top 1% AE anomalies: {len(idx_ae)}")

if __name__ == "__main__":
    main()