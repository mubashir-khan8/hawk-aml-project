# Phase 3 — Feature Engineering

Phase 3 transforms the cleaned transaction and KYC datasets into a rich, behavior‑aware feature matrix suitable for anomaly detection, risk scoring, and real‑time AML monitoring. This is the stage where raw financial records evolve into actionable intelligence that an AML model can learn from.

---

## Objectives of Phase 3

- Combine transaction data with customer KYC profiles  
- Engineer AML‑specific behavioral, temporal, and risk features  
- Prepare a production‑scale feature dataset for machine learning  
- Validate data quality, completeness, and consistency  
- Ensure the feature pipeline supports real‑time scoring in later phases  

---

## 1. Data Loading & KYC Enrichment

The feature pipeline loads:

- `transactions_clean.csv` — processed PaySim transactions  
- `kyc_profiles.csv` — synthetic customer KYC data  

These datasets are merged on `customer_id`, enriching each transaction with:

- customer demographics  
- country  
- occupation  
- risk rating  
- account open date  

**Why this matters:**  
AML systems rely on both behavioral patterns and customer risk profiles. Merging KYC with transactions enables risk‑based modeling and explainable alerts.

---

## 2. Transaction-Level Features

Several features describing the transaction itself were engineered:

- **`log_amount`** — log-transformed amount to reduce skew  
- **`hour`** — hour of day extracted from timestamp  
- **`day_of_week`** — weekday indicator  

These features help detect unusual timing or abnormal transaction sizes.

---

## 3. Behavioral (Time-Series) Features

Rolling windows were computed per customer to capture behavioral patterns:

- **`avg_amount_7d`** — rolling 7‑day average transaction amount  
- **`amount_deviation`** — difference between current amount and 7‑day average  
- **`tx_count_24h`** — rolling 24‑hour transaction count  

These features capture:

- spending patterns  
- sudden spikes or drops  
- transaction velocity  
- deviations from normal behavior  

**Why this matters:**  
Modern AML systems do not flag transactions based on absolute values alone. They flag unusual behavior for that specific customer.

---

## 4. Risk Features

KYC risk ratings were mapped to numeric values:

- Low → 1  
- Medium → 2  
- High → 3  

This enables risk‑based scoring and allows models to learn interactions such as:

- high‑risk customer + unusual amount  
- high‑risk customer + abnormal timing  
- high‑risk customer + high velocity  

---

## 5. Data Quality Validation

A dedicated inspection notebook was created to validate:

- **Row count:** 6.36M transactions  
- **Schema:** all expected columns present  
- **Missing values:** none detected in sampled data  
- **Statistical summary:** realistic distributions for amounts, balances, timestamps, and engineered features  
- **Time range:** 2020‑01‑01 to 2020‑01‑31 (consistent with PaySim)  

This ensures the feature dataset is clean, consistent, and ready for modeling.

---

## 6. Output of Phase 3

The final feature dataset is saved as:
data/processed/transactions_features.csv


This dataset contains:

- raw transaction attributes  
- enriched KYC attributes  
- temporal features  
- behavioral rolling-window features  
- risk-based features  

It serves as the foundation for Phase 4, where anomaly detection models (Isolation Forest, Autoencoder, and hybrid rule‑ML approaches) will be trained.