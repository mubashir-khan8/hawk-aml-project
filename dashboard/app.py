import streamlit as st
import requests
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# ---------------------------------------------------------
# Example Transactions (Low / Medium / High)
# ---------------------------------------------------------
EXAMPLES = {
    "Low": {
        "customer_id": "CUST1001",
        "amount": 120.50,
        "balance_before": 5400.0,
        "balance_after": 5280.0,
        "tx_type": "PAYMENT",
        "country": "Germany",
        "age": 32,
        "risk_rating": "Low",
        "hour": 14,
        "day_of_week": 2,
        "avg_amount_7d": 110.0,
        "tx_count_24h": 1,
        "risk_score": 1
    },
    "Medium": {
        "customer_id": "CUST2001",
        "amount": 2500.0,
        "balance_before": 8000.0,
        "balance_after": 5500.0,
        "tx_type": "TRANSFER",
        "country": "France",
        "age": 45,
        "risk_rating": "Medium",
        "hour": 22,
        "day_of_week": 5,
        "avg_amount_7d": 900.0,
        "tx_count_24h": 4,
        "risk_score": 2
    },
    "High": {
        "customer_id": "CUST3001",
        "amount": 15000.0,
        "balance_before": 20000.0,
        "balance_after": 5000.0,
        "tx_type": "CASH_OUT",
        "country": "USA",
        "age": 29,
        "risk_rating": "High",
        "hour": 3,
        "day_of_week": 6,
        "avg_amount_7d": 2000.0,
        "tx_count_24h": 8,
        "risk_score": 4
    }
}

# ---------------------------------------------------------
# AE Reconstruction Heatmap
# ---------------------------------------------------------
def plot_ae_heatmap(error_dict):
    df = pd.DataFrame.from_dict(error_dict, orient="index", columns=["Reconstruction Error"])
    df = df.sort_values("Reconstruction Error", ascending=False)

    fig, ax = plt.subplots(figsize=(6, 4))
    sns.heatmap(df, annot=True, cmap="Reds", fmt=".4f", ax=ax)
    ax.set_title("AE Reconstruction Error per Feature")
    return fig

# ---------------------------------------------------------
# Streamlit Setup
# ---------------------------------------------------------
st.set_page_config(page_title="HAWK AML Dashboard", layout="wide")
API_URL = "http://localhost:8000/score"

# ---------------------------------------------------------
# Score Bar Component
# ---------------------------------------------------------
def score_bar(label, value, max_value=2.0, level="Low"):
    colors = {
        "Low": "#4CAF50",
        "Medium": "#FF9800",
        "High": "#F44336"
    }
    color = colors.get(level, "#4CAF50")
    percentage = min(value / max_value, 1.0) * 100

    st.markdown(f"""
        <div style="margin-bottom:10px;">
            <strong>{label}: {value:.4f} ({level})</strong>
            <div style="background-color:#e0e0e0; border-radius:5px; height:18px;">
                <div style="
                    width:{percentage}%;
                    background-color:{color};
                    height:18px;
                    border-radius:5px;">
                </div>
            </div>
        </div>
    """, unsafe_allow_html=True)

# ---------------------------------------------------------
# Textual Explainability
# ---------------------------------------------------------
def generate_explanation(tx, scores):
    explanation = []

    # Combined risk
    if scores["risk_label"] == "High":
        explanation.append(
            "The transaction is classified as **High Risk** due to elevated anomaly scores "
            "from both the Autoencoder and Isolation Forest models."
        )
    elif scores["risk_label"] == "Medium":
        explanation.append(
            "The transaction is classified as **Medium Risk**, indicating moderate deviation "
            "from expected customer behavior."
        )
    else:
        explanation.append(
            "The transaction is classified as **Low Risk**, showing no significant anomalies."
        )

    # AE reasoning
    if scores["ae_level"] == "High":
        explanation.append(
            "- The **Autoencoder reconstruction error is high**, meaning the numeric behavior "
            "differs significantly from the customer’s historical pattern."
        )
    elif scores["ae_level"] == "Medium":
        explanation.append(
            "- The **Autoencoder shows moderate deviation**, suggesting partial unusual behavior."
        )
    else:
        explanation.append(
            "- The **Autoencoder reconstruction error is low**, indicating normal numeric behavior."
        )

    # IF reasoning
    if scores["if_level"] == "High":
        explanation.append(
            "- The **Isolation Forest flagged this transaction as highly anomalous**, "
            "likely due to rare categorical or behavioral patterns."
        )
    elif scores["if_level"] == "Medium":
        explanation.append(
            "- The **Isolation Forest shows moderate anomaly**, suggesting some unusual patterns."
        )
    else:
        explanation.append(
            "- The **Isolation Forest anomaly score is low**, indicating typical behavior."
        )

    # Feature-based reasoning
    if tx["amount"] > tx["avg_amount_7d"] * 2:
        explanation.append(
            f"- The transaction amount ({tx['amount']}) is significantly higher than the "
            f"7‑day average ({tx['avg_amount_7d']})."
        )

    if tx["tx_count_24h"] > 5:
        explanation.append(
            "- The customer has an unusually high number of transactions in the last 24 hours."
        )

    if tx["risk_score"] >= 3:
        explanation.append(
            "- The customer has a **high internal risk score**, increasing overall risk."
        )

    return "\n".join(explanation)

# ---------------------------------------------------------
# Sidebar: Example Transactions
# ---------------------------------------------------------
st.sidebar.title("Example Transactions")
example_choice = st.sidebar.radio("Load an example:", ["None", "Low", "Medium", "High"])
example = EXAMPLES[example_choice] if example_choice != "None" else None

# ---------------------------------------------------------
# Main UI
# ---------------------------------------------------------
st.title("HAWK AML – Transaction Risk Scoring Dashboard")
st.markdown("Enter transaction details below or load an example from the sidebar.")

# ---------------------------------------------------------
# Input Form
# ---------------------------------------------------------
with st.form("tx_form"):
    customer_id = st.text_input("Customer ID", example["customer_id"] if example else "CUST12345")
    amount = st.number_input("Amount", min_value=0.0, value=example["amount"] if example else 12500.75)
    balance_before = st.number_input("Balance Before", value=example["balance_before"] if example else 54000.0)
    balance_after = st.number_input("Balance After", value=example["balance_after"] if example else 41500.75)

    tx_type = st.selectbox(
        "Transaction Type",
        ["CASH_OUT", "PAYMENT", "TRANSFER"],
        index=(["CASH_OUT", "PAYMENT", "TRANSFER"].index(example["tx_type"]) if example else 0)
    )

    country = st.selectbox(
        "Country",
        ["Germany", "France", "USA", "UK"],
        index=(["Germany", "France", "USA", "UK"].index(example["country"]) if example else 0)
    )

    age = st.number_input("Age", min_value=18, value=example["age"] if example else 34)

    risk_rating = st.selectbox(
        "Customer Risk Rating",
        ["Low", "Medium", "High"],
        index=(["Low", "Medium", "High"].index(example["risk_rating"]) if example else 0)
    )

    hour = st.number_input("Hour of Day", min_value=0, max_value=23, value=example["hour"] if example else 14)
    day_of_week = st.number_input("Day of Week (0=Mon)", min_value=0, max_value=6,
                                  value=example["day_of_week"] if example else 3)

    avg_amount_7d = st.number_input("Avg Amount (7 days)", value=example["avg_amount_7d"] if example else 9800.50)
    tx_count_24h = st.number_input("Tx Count (24h)", value=example["tx_count_24h"] if example else 3)
    risk_score = st.number_input("Customer Risk Score", value=example["risk_score"] if example else 2)

    submitted = st.form_submit_button("Score Transaction")

# ---------------------------------------------------------
# API Call + Results
# ---------------------------------------------------------
if submitted:
    payload = {
        "customer_id": customer_id,
        "amount": amount,
        "balance_before": balance_before,
        "balance_after": balance_after,
        "tx_type": tx_type,
        "country": country,
        "age": age,
        "risk_rating": risk_rating,
        "hour": hour,
        "day_of_week": day_of_week,
        "avg_amount_7d": avg_amount_7d,
        "tx_count_24h": tx_count_24h,
        "risk_score": risk_score
    }

    try:
        response = requests.post(API_URL, json=payload)
    except Exception as e:
        st.error(f"Could not reach scoring API: {e}")
    else:
        if response.status_code == 200:
            result = response.json()

            st.subheader("Risk Assessment")

            # Risk badge
            color = {"High": "red", "Medium": "orange", "Low": "green"}[result["risk_label"]]
            st.markdown(f"<h2 style='color:{color};'>Risk: {result['risk_label']}</h2>", unsafe_allow_html=True)

            # Score bars
            st.write("### Score Breakdown")
            score_bar("AE Score", result["score_ae"], max_value=1.5, level=result["ae_level"])
            score_bar("IF Score", result["score_if"], max_value=1.5, level=result["if_level"])
            score_bar("Combined Score", result["score_combined"], max_value=2.0, level=result["risk_label"])

            # Explainability
            st.write("### Explainability")
            explanation = generate_explanation(payload, result)
            st.markdown(
                f"<div style='background-color:#f7f7f7; padding:15px; border-radius:8px;'>"
                f"{explanation.replace(chr(10), '<br>')}"
                f"</div>",
                unsafe_allow_html=True
            )

            # AE Heatmap
            st.write("### AE Reconstruction Heatmap")
            fig = plot_ae_heatmap(result["ae_feature_errors"])
            st.pyplot(fig)

        else:
            st.error(f"API error: {response.status_code} - {response.text}")
