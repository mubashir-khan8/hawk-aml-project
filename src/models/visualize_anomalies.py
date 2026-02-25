import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/processed/hybrid_scores.csv")

# Histogram of hybrid scores
plt.figure(figsize=(8, 4))
df["score_hybrid"].hist(bins=50)
plt.title("Hybrid score distribution")
plt.xlabel("score_hybrid")
plt.ylabel("count")
plt.tight_layout()
plt.show()

# Scatter: amount vs hybrid score (sample to avoid overplotting)
df_sample = df.sample(n=50000, random_state=42) if len(df) > 50000 else df

plt.figure(figsize=(8, 4))
plt.scatter(df_sample["amount"], df_sample["score_hybrid"], alpha=0.3, s=5)
plt.title("Amount vs hybrid score")
plt.xlabel("amount")
plt.ylabel("score_hybrid")
plt.tight_layout()
plt.show()

# Boxplot: hybrid score by tx_type (top 4)
top_types = df["tx_type"].value_counts().head(4).index
df_top_types = df[df["tx_type"].isin(top_types)]

plt.figure(figsize=(8, 4))
df_top_types.boxplot(column="score_hybrid", by="tx_type")
plt.title("Hybrid score by tx_type")
plt.suptitle("")
plt.xlabel("tx_type")
plt.ylabel("score_hybrid")
plt.tight_layout()
plt.show()