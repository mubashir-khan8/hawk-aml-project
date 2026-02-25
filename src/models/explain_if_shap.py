import numpy as np
import pandas as pd
import joblib
import shap

from .preprocess_utils import (
    load_data, time_split,
    NUMERIC_COLS, CAT_COLS, DROP_COLS,
    load_cat_encoders, encode_cats,
)

from pathlib import Path

DATA_PATH = Path("data/processed/transactions_features.csv")
MODEL_DIR = Path("models")

def main():
    df = load_data(DATA_PATH)
    _, df_test = time_split(df)

    # Keep all original cols for context, but build features separately
    df_features = df_test.drop(columns=DROP_COLS)

    encoders = load_cat_encoders()
    cat_encoded = encode_cats(df_features, encoders)

    for col in CAT_COLS:
        df_features[f"{col}_idx"] = cat_encoded[col]

    if_features = NUMERIC_COLS + [f"{c}_idx" for c in CAT_COLS]

    scaler_if = joblib.load(MODEL_DIR / "scaler_if.pkl")
    model_if = joblib.load(MODEL_DIR / "isolation_forest.pkl")

    X_if = scaler_if.transform(df_features[if_features])

    # Sample for SHAP (to keep it fast)
    n_sample = min(2000, X_if.shape[0])
    X_sample = X_if[:n_sample]
    df_sample = df_features.iloc[:n_sample].copy()

    explainer = shap.TreeExplainer(model_if)
    shap_values = explainer.shap_values(X_sample)

    print("Computed SHAP values for Isolation Forest on sample:", X_sample.shape)

    # Summary plot (feature importance)
    shap.summary_plot(shap_values, X_sample, feature_names=if_features, show=True)

    # Optional: save mean |SHAP| per feature
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    importance = pd.Series(mean_abs_shap, index=if_features).sort_values(ascending=False)
    importance.to_csv("data/processed/if_shap_feature_importance.csv")
    print("Saved SHAP feature importance to data/processed/if_shap_feature_importance.csv")

if __name__ == "__main__":
    main()