## Phase 2 — Data Preparation

This phase prepares all datasets required for building a realistic, production-style AML system.  
The goal is to transform raw financial transactions into clean, structured, and enriched data that can be used for feature engineering, model training, and real-time streaming.

### ✔ Transaction Data (PaySim)
The PaySim dataset (470 MB) was added to `data/raw/` as the core transaction source.  
PaySim provides millions of synthetic mobile-money transactions, making it ideal for AML research and anomaly detection.

A data preparation module was created under `src/data_prep/` with the script `prepare_transactions.py` to:

- load the raw PaySim CSV  
- standardize column names (customer_id, amount, tx_type, balances, timestamp)  
- generate a synthetic `transaction_id`  
- convert the PaySim `step` column into a real timestamp  
- output a clean, normalized dataset  

The cleaned dataset is saved to:
data/processed/transactions_clean.csv


This file becomes the foundation for all downstream AML logic.

---

### ✔ KYC Profile Generation
AML systems require customer-level information (KYC).  
A script `prepare_kyc.py` was created to:

- extract unique customer IDs from the cleaned transactions  
- generate synthetic KYC profiles using the Faker library  
- assign attributes such as name, country, age, occupation, and risk rating  

To maintain performance and realism, a representative sample of customers is used rather than generating millions of profiles.

The generated KYC dataset is saved to:
data/reference/kyc_profiles.cs


This enables customer-level enrichment during feature engineering and model scoring.

---

### ✔ Sanctions / Watchlist Data
A synthetic sanctions list was created using `prepare_sanctions.py`.  
This simulates OFAC/EU/UN-style watchlists commonly used in AML screening.

The sanctions file includes:

- entity name  
- country  
- list type (OFAC, EU, UN)

It is stored at:
data/reference/sanctions_list.csv


This prepares the system for future name-screening and risk-scoring logic.

---

### ✔ Data Folder Structure
The following structure was established to mirror enterprise data pipelines:
data/ ├── raw/               # Original datasets (PaySim) ├── processed/         # Cleaned, standardized transaction data ├── reference/         # KYC profiles, sanctions lists, risk tables └── streaming_samples/ # Future real-time Kafka-ready samples



This ensures clean separation between raw, processed, and reference data.

---

### ✔ Outcome of Phase 2
By the end of this phase, the system has:

- a normalized transaction dataset  
- synthetic but realistic KYC profiles  
- a sanctions/watchlist dataset  
- a modular data preparation pipeline  
- a production-style data directory structure  

This completes the data foundation required for feature engineering, anomaly detection, and real-time AML scoring in later phases.