import pandas as pd
import requests

API_URL = "http://127.0.0.1:8000/score_batch"

df = pd.read_csv("data/processed/transactions_features.csv")

records = df.head(100).to_dict(orient="records")

payload = {"transactions": records}

r = requests.post(API_URL, json=payload)
scores = r.json()

out = pd.DataFrame(scores)
out.to_csv("data/outputs/nightly_scores.csv", index=False)

print("Nightly batch scoring complete.")
