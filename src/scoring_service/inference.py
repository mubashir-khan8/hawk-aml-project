import json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import torch
import logging

from src.models.preprocess_utils import NUMERIC_COLS, CAT_COLS, encode_cats
from src.models.train_autoencoder import EmbeddingAutoencoder

logger = logging.getLogger("hawk-aml")

MODEL_DIR = Path("models")

# ============================================================
# 1. Load metadata (thresholds + normalization)
# ============================================================
with open(MODEL_DIR / "model_metadata.json") as f:
    metadata = json.load(f)

AE_LOW = metadata["ae_thresholds"]["low"]
AE_MED = metadata["ae_thresholds"]["medium"]
IF_LOW = metadata["if_thresholds"]["low"]
IF_MED = metadata["if_thresholds"]["medium"]
COMB_LOW = metadata["combined_thresholds"]["low"]
COMB_MED = metadata["combined_thresholds"]["medium"]

AE_MEAN = metadata["normalization"]["ae_mean"]
AE_STD = metadata["normalization"]["ae_std"]
IF_MEAN = metadata["normalization"]["if_mean"]
IF_STD = metadata["normalization"]["if_std"]

# ============================================================
# 2. Load encoders
# ============================================================
with open(MODEL_DIR / "cat_encoders.json") as f:
    CAT_ENCODERS = json.load(f)

# ============================================================
# 3. Load scalers + IF model
# ============================================================
SCALER_IF = joblib.load(MODEL_DIR / "scaler_if.pkl")
SCALER_AE = joblib.load(MODEL_DIR / "scaler_ae.pkl")
MODEL_IF = joblib.load(MODEL_DIR / "isolation_forest.pkl")

NUMERIC_COLS_AE = list(SCALER_AE.feature_names_in_)
NUMERIC_COLS_IF = list(SCALER_IF.feature_names_in_)

# ============================================================
# 4. Rebuild AE model EXACTLY like training
# ============================================================
cat_cardinalities = {col: len(CAT_ENCODERS[col]) for col in CAT_COLS}

AE_MODEL = EmbeddingAutoencoder(
    num_numeric=len(NUMERIC_COLS_AE),
    cat_cardinalities=cat_cardinalities,
    emb_dims=4
)

state_dict = torch.load(MODEL_DIR / "autoencoder.pt", map_location="cpu")
AE_MODEL.load_state_dict(state_dict)
AE_MODEL.eval()

# ============================================================
# 5. IF preprocessing helper
# ============================================================
def prepare_if_features(df: pd.DataFrame):
    cat_encoded = encode_cats(df, CAT_ENCODERS)

    for col in CAT_COLS:
        df[col + "_idx"] = cat_encoded[col]

    return SCALER_IF.transform(df[NUMERIC_COLS_IF])

# ============================================================
# 6. Risk classification
# ============================================================
def classify_risk(score_ae, score_if, score_combined):
    if score_combined > COMB_MED:
        risk_label = "High"
    elif score_combined > COMB_LOW:
        risk_label = "Medium"
    else:
        risk_label = "Low"

    if score_ae > AE_MED:
        ae_level = "High"
    elif score_ae > AE_LOW:
        ae_level = "Medium"
    else:
        ae_level = "Low"

    if score_if > IF_MED:
        if_level = "High"
    elif score_if > IF_LOW:
        if_level = "Medium"
    else:
        if_level = "Low"

    return risk_label, ae_level, if_level

# ============================================================
# 7. Main scoring function
# ============================================================
def score_transaction(feature_dict: dict) -> dict:

    # Derived features
    feature_dict["log_amount"] = np.log1p(feature_dict["amount"])
    feature_dict["amount_deviation"] = (
        feature_dict["amount"] - feature_dict["avg_amount_7d"]
    )

    # Convert to DataFrame
    df = pd.DataFrame([feature_dict])

    # -----------------------------
    # AE numeric input
    # -----------------------------
    x_num_ae = SCALER_AE.transform(df[NUMERIC_COLS_AE])
    x_num_ae_tensor = torch.tensor(x_num_ae, dtype=torch.float32)

    # AE categorical input
    cat_encoded = encode_cats(df, CAT_ENCODERS)
    x_cat_ae = {
        col: torch.tensor(cat_encoded[col].values, dtype=torch.long)
        for col in CAT_COLS
    }

    # -----------------------------
    # AE forward pass
    # -----------------------------
    with torch.no_grad():
        recon = AE_MODEL(x_num_ae_tensor, x_cat_ae).numpy()

    # -----------------------------
    # AE reconstruction error per feature
    # -----------------------------
    recon_errors = (x_num_ae - recon[:, :len(NUMERIC_COLS_AE)]) ** 2
    recon_errors = recon_errors.flatten()

    recon_error_dict = {
        NUMERIC_COLS_AE[i]: float(recon_errors[i])
        for i in range(len(NUMERIC_COLS_AE))
    }

    # AE score (mean squared error)
    score_ae = float(np.mean(recon_errors))

    # -----------------------------
    # IF score
    # -----------------------------
    df_if = df.copy()
    x_if = prepare_if_features(df_if)
    score_if = float(-MODEL_IF.decision_function(x_if)[0])

    # -----------------------------
    # Combined score (normalized)
    # -----------------------------
    score_if_norm = (score_if - IF_MEAN) / IF_STD
    score_ae_norm = (score_ae - AE_MEAN) / AE_STD
    score_combined = 0.5 * score_if_norm + 0.5 * score_ae_norm

    # -----------------------------
    # Risk classification
    # -----------------------------
    risk_label, ae_level, if_level = classify_risk(
        score_ae, score_if, score_combined
    )

    # Logging
    logger.info(
        f"Scored tx customer_id={feature_dict.get('customer_id')} "
        f"score_if={score_if:.4f} score_ae={score_ae:.4f} "
        f"score_combined={score_combined:.4f} risk={risk_label}"
    )

    return {
        "score_if": score_if,
        "score_ae": score_ae,
        "score_combined": score_combined,
        "risk_label": risk_label,
        "ae_level": ae_level,
        "if_level": if_level,
        "ae_feature_errors": recon_error_dict
    }
