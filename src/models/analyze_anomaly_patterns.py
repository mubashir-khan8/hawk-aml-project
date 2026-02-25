import pandas as pd

df = pd.read_csv("data/processed/hybrid_scores.csv")

# Top 1% anomalies
top_k = int(0.01 * len(df))
df_top = df.sort_values("score_hybrid", ascending=False).head(top_k)

print("\n=== Top anomaly counts by tx_type ===")
print(df_top["tx_type"].value_counts())

print("\n=== Top anomaly counts by risk_rating ===")
print(df_top["risk_rating"].value_counts())

print("\n=== Top anomaly counts by country (top 10) ===")
print(df_top["country"].value_counts().head(10))

print("\n=== Top anomaly counts by customer_id (top 10) ===")
print(df_top["customer_id"].value_counts().head(10))

print("\n=== Summary statistics for amount in anomalies ===")
print(df_top["amount"].describe())