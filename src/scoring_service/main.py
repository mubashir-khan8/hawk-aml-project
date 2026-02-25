import logging
from fastapi import FastAPI

from .schemas import Transaction, BatchRequest
from .inference import score_transaction

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("hawk-aml")

app = FastAPI(
    title="HAWK AML Scoring Service",
    version="1.0"
)

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/score")
def score_single(tx: Transaction):
    """
    Score a single transaction.
    """
    tx_dict = tx.model_dump()

    result = score_transaction(tx_dict)
    return result

@app.post("/score_batch")
def score_batch(req: BatchRequest):
    """
    Score a batch of transactions.
    """
    return [score_transaction(t.model_dump()) for t in req.transactions]


@app.post("/explain")
def explain_single(tx: Transaction):
    """
    Return both the features and the scores for debugging / explainability.
    """
    tx_dict = tx.model_dump()

    scores = score_transaction(tx_dict)
    return {
        "ae_feature_errors": scores["ae_feature_errors"],
        "features": tx_dict,
        "scores": scores
    }
