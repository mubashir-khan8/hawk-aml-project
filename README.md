# HAWK AML - Real‑Time Transaction Anomaly Detection  
### Autoencoder + Isolation Forest • FastAPI Scoring Service • Streamlit Dashboard • Explainability

This project is an end‑to‑end **Anti‑Money Laundering (AML) anomaly detection system**, inspired by the architecture and product philosophy of **Hawk AI**.  
It combines **machine learning**, **real‑time scoring**, and **analyst‑friendly explainability** into a clean, production‑style solution.

---

## Project Overview

Financial crime detection requires more than just a model — it requires a **full system**:

- A robust anomaly detection engine  
- A real‑time scoring API  
- A dashboard for analysts  
- Explainability for regulators  
- Clean engineering and reproducibility  

This project delivers exactly that.

It uses a **hybrid anomaly detection approach**:

- **Autoencoder (AE)** → Detects customer‑specific numeric anomalies  
- **Isolation Forest (IF)** → Detects population‑level behavioral anomalies  
- **Combined Score** → Final AML risk classification (Low / Medium / High)

The system is fully modular, testable, and easy to extend.

---

## Key Features

### **1. Machine Learning Engine**
- Autoencoder trained on numeric behavioral features  
- Isolation Forest trained on mixed categorical + numeric features  
- Metadata‑driven thresholds (no hardcoding)  
- Normalization + preprocessing aligned with training pipeline  

### **2. FastAPI Scoring Service**
- `/score` → Score a single transaction  
- `/score_batch` → Score multiple transactions  
- `/explain` → Combined explainability  
- `/health` → Service health check  
- Fully tested with `pytest`

### **3. Streamlit Dashboard**
- Clean UI for analysts  
- Visual score bars  
- AE reconstruction heatmap  
- Textual explainability  
- Example transactions (Low / Medium / High)  
- Real‑time scoring via API  

### **4. Explainability**
- AE reconstruction error per feature  
- IF anomaly reasoning  
- Human‑readable explanations  
- Risk justification for compliance teams  

---

## System Architecture

Below is the high‑level architecture of the AML system.

```mermaid
flowchart LR
    A[Transaction Input] --> B[FastAPI Scoring Service]

    B --> C1[Preprocessing Layer]
    C1 --> D1[Autoencoder Model]
    C1 --> D2[Isolation Forest Model]

    D1 --> E1[AE Score]
    D2 --> E2[IF Score]

    E1 --> F[Score Combiner]
    E2 --> F

    F --> G[Risk Classification]

    G --> H[Streamlit Dashboard]
    E1 --> H
    E2 --> H
    C1 --> H


Dashboard Preview

Risk score visualization

AE reconstruction heatmap

Explainability panel

Example transactions

Project Structure
hawk-aml-project/
│
├── src/
│   ├── scoring_service/
│   │   ├── main.py              # FastAPI app
│   │   ├── inference.py         # Scoring logic
│   │   ├── preprocess.py        # Preprocessing pipeline
│   │   ├── schemas.py           # Pydantic models
│   │   └── utils.py
│   └── models/
│       ├── ae_model.pt
│       ├── if_model.pkl
│       └── model_metadata.json
│
├── dashboard/
│   └── app.py                   # Streamlit dashboard
│
├── tests/
│   └── test_scoring.py          # Pytest suite
│
├── notebooks/
│   └── training.ipynb           # Model training
│
└── README.md

How to Run the System
1. Start the API
bash
uvicorn src.scoring_service.main:app --reload
2. Start the Dashboard
bash
streamlit run dashboard/app.py

Running Tests
bash
pytest -q


Explainability Examples
AE Reconstruction Heatmap
Shows which numeric features deviated most from the customer’s historical pattern.

Textual Explanation
Explains:

Why AE flagged the transaction

Why IF flagged the transaction

Which features contributed

Final risk reasoning



Author
Mubashar Khan  
Master’s in Industrial AI
Hochschule Albstadt‑Sigmaringen
Focused on ML Engineering, AML Systems, and Real‑Time AI Infrastructure