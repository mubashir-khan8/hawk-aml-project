from pydantic import BaseModel
from typing import List

class Transaction(BaseModel):
    customer_id: str
    amount: float
    balance_before: float
    balance_after: float
    tx_type: str
    country: str
    age: int
    risk_rating: str
    hour: int
    day_of_week: int
    avg_amount_7d: float
    tx_count_24h: float
    risk_score: float   # ← REQUIRED for IF model

class BatchRequest(BaseModel):
    transactions: List[Transaction]
