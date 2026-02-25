# Phase 4 - Unsupervised Anomaly Detection Engine  
### Isolation Forest + Autoencoder (Embeddings) + Hybrid Scoring + Explainability

Phase 4 implements the core anomaly‑detection engine of the AML platform.  
It combines **Isolation Forest**, a **PyTorch Autoencoder with categorical embeddings**, and a **hybrid scoring layer** to detect suspicious financial transactions without labels.  
This architecture is inspired by modern AML systems such as Hawk AI, Feedzai, and SAS AML.

---

## Objectives of Phase 4

- Build a **production‑grade anomaly detection pipeline**
- Use **categorical embeddings** for high‑cardinality features (country, tx_type, risk_rating)
- Train:
  - **Isolation Forest** on numeric + indexed categorical features  
  - **Autoencoder** on numeric + embedded categorical features  
- Evaluate both models in an **unsupervised** setting
- Combine them into a **hybrid anomaly score**
- Generate explainability using **SHAP**
- Produce anomaly insights for dashboards and API scoring

---

## Architecture Overview

data/processed/transactions_features.csv │ ▼ preprocess_utils.py (scaling, encoding, time split) │ ┌──────────────┼────────────────┐ │                              │ ▼                              ▼ Isolation Forest           Autoencoder (PyTorch) (numeric + cat idx)        (numeric + embeddings) │                              │ │                              │ ▼                              ▼ IF anomaly score           AE reconstruction error │ ▼ Hybrid Scoring Layer │ ▼ hybrid_scores.csv + anomaly insights



---

## Files Introduced in Phase 4

| File | Purpose |
|------|---------|
| `preprocess_utils.py` | Shared preprocessing: encoders, scalers, time split |
| `train_isolation_forest.py` | Train Isolation Forest model |
| `train_autoencoder.py` | Train Autoencoder with embeddings |
| `evaluate_models.py` | Unsupervised evaluation of IF + AE |
| `hybrid_scoring.py` | Combine IF + AE + rules into hybrid score |
| `inference.py` | Real‑time scoring function |
| `analyze_anomaly_patterns.py` | Analyze anomaly clusters |
| `visualize_anomalies.py` | Plot score distributions |
| `explain_if_shap.py` | SHAP explainability for IF |

---

## Key Features

### **1. Categorical Embeddings**
The Autoencoder uses learned embeddings for:

- `tx_type`
- `risk_rating`
- `country`

This allows the model to learn:

- jurisdiction risk patterns  
- transaction‑type behavior  
- customer risk profiles  

---

### **2. Isolation Forest**
Trained on:

- scaled numeric features  
- categorical indices  

It captures:

- extreme outliers  
- high‑value anomalies  
- unusual balance movements  

---

### **3. Autoencoder (PyTorch)**
Trained on:

- scaled numeric features  
- embedded categorical features  

It captures:

- subtle behavioral anomalies  
- deviations from customer history  
- unusual combinations of features  

---

### **4. Hybrid Scoring**
Final anomaly score:

0.4 * IF_norm
- 0.4 * AE_norm
- 0.1 * risk_score
- 0.1 * (rule_high_risk_rating + rule_amount_spike + rule_velocity)



This blends:

- statistical anomalies  
- reconstruction anomalies  
- risk-based rules  
- customer risk profile  

---

### **5. SHAP Explainability**
SHAP is used to interpret Isolation Forest outputs.

Top features include:

- balance_after  
- balance_before  
- tx_type  
- country  
- log_amount  
- avg_amount_7d  

This provides regulator‑friendly explanations.

---

## Results & Insights

### **Hybrid Score Distribution**
The distribution is **bimodal**, indicating:

- a large cluster of normal transactions  
- a secondary cluster of borderline anomalies  
- a long tail of high‑risk anomalies  

This is typical of real AML systems.

---

### **Anomaly Patterns**
Top anomaly drivers:

- **CASH_IN** and **TRANSFER** transactions  
- **High‑risk customers**  
- **High‑risk countries** (Congo, Venezuela, Albania, Ukraine, etc.)  
- **High‑value transactions** (median anomaly ≈ 418k, max ≈ 17M)  
- **Behavioral anomalies** (small amounts but high risk)  

---

### **SHAP Feature Importance**
Most influential features:

1. balance_after  
2. balance_before  
3. tx_type  
4. country  
5. log_amount  
6. avg_amount_7d  
7. risk_score  

This confirms the model is learning meaningful AML patterns.

---

## How to Run Phase 4

### Train Isolation Forest
python -m src.models.train_isolation_forest


### Train Autoencoder
python -m src.models.train_autoencoder


### Evaluate Models
python -m src.models.evaluate_models


### Generate Hybrid Scores
python -m src.models.hybrid_scoring


### Analyze Anomaly Patterns
python -m src.models.analyze_anomaly_patterns


### Visualize Anomalies
python -m src.models.visualize_anomalies


### Explainability (SHAP)
python -m src.models.explain_if_shap


---

## What Phase 4 Achieves

By the end of this phase, the AML engine can:

- Detect high‑value anomalies  
- Detect behavioral anomalies  
- Detect jurisdictional risk  
- Detect transaction‑type risk  
- Detect customer‑risk anomalies  
- Explain anomalies using SHAP  
- Produce hybrid anomaly scores for dashboards and APIs  

This is now a **production‑grade anomaly detection system**.

```mermaid
flowchart LR
    A[Raw transactions\nCSV / DB] --> B[Feature engineering\ntransactions_features.csv]

    B --> C[Preprocessing utils\n(load_data, time_split,\nscaler, encoders)]
    
    C --> D[Isolation Forest\n(train_isolation_forest.py)]
    C --> E[Autoencoder + Embeddings\n(train_autoencoder.py)]

    D --> F[IF anomaly scores]
    E --> G[AE reconstruction errors]

    F --> H[Hybrid scoring\n(hybrid_scoring.py)]
    G --> H

    H --> I[hybrid_scores.csv]

    I --> J[Anomaly analysis\n(analyze_anomaly_patterns.py)]
    I --> K[Visualizations\n(visualize_anomalies.py)]
    I --> L[Explainability\n(explain_if_shap.py)]
