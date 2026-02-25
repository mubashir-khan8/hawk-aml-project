import pandas as pd

df = pd.read_csv("data/processed/hybrid_scores.csv")

# Sort by hybrid score descending
df_sorted = df.sort_values("score_hybrid", ascending=False)

# Save top 1000 anomalies
df_sorted.head(1000).to_csv("data/processed/top_1000_anomalies.csv", index=False)

print("Saved top 1000 anomalies to data/processed/top_1000_anomalies.csv")
print(df_sorted.head(10))