import pandas as pd
import shap
import joblib
from pathlib import Path

DATA_PATH = Path("data/processed/transactions_features.csv")
MODEL_DIR = Path("models")

FEATURE_COLUMNS = [
    "amount", "log_amount", "balance_before", "balance_after",
    "hour", "day_of_week", "avg_amount_7d", "amount_deviation",
    "tx_count_24h", "risk_score"
]

def main():
    df = pd.read_csv(DATA_PATH, parse_dates=["timestamp"])
    df = df.sort_values("timestamp")

    split_time = df["timestamp"].quantile(0.8)
    df_test = df[df["timestamp"] > split_time]

    scaler = joblib.load(MODEL_DIR / "scaler.pkl")
    X_test = scaler.transform(df_test[FEATURE_COLUMNS])

    model_if = joblib.load(MODEL_DIR / "isolation_forest.pkl")

    explainer = shap.TreeExplainer(model_if)
    shap_values = explainer.shap_values(X_test)

    shap.summary_plot(shap_values, X_test, feature_names=FEATURE_COLUMNS)

if __name__ == "__main__":
    main()