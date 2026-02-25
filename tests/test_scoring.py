
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from fastapi.testclient import TestClient
from src.scoring_service.main import app

import json
from fastapi.testclient import TestClient

from src.scoring_service.main import app

client = TestClient(app)

def test_score_single_transaction():
    sample_tx = {
        "customer_id": "CUST12345",
        "amount": 12500.75,
        "balance_before": 54000.00,
        "balance_after": 41500.75,
        "tx_type": "CASH_OUT",
        "country": "Germany",
        "age": 34,
        "risk_rating": "Medium",
        "hour": 14,
        "day_of_week": 3,
        "avg_amount_7d": 9800.50,
        "tx_count_24h": 3,
        "risk_score": 2
    }

    response = client.post("/score", json=sample_tx)
    assert response.status_code == 200

    data = response.json()
    print("\nScore Response:", json.dumps(data, indent=2))

    # Validate required fields
    assert "score_if" in data
    assert "score_ae" in data
    assert "score_combined" in data
    assert "risk_label" in data
    assert "ae_level" in data
    assert "if_level" in data

def test_score_batch():
    batch = {
        "transactions": [
            {
                "customer_id": "CUST12345",
                "amount": 12500.75,
                "balance_before": 54000.00,
                "balance_after": 41500.75,
                "tx_type": "CASH_OUT",
                "country": "Germany",
                "age": 34,
                "risk_rating": "Medium",
                "hour": 14,
                "day_of_week": 3,
                "avg_amount_7d": 9800.50,
                "tx_count_24h": 3,
                "risk_score": 2
            },
            {
                "customer_id": "CUST67890",
                "amount": 250.00,
                "balance_before": 1200.00,
                "balance_after": 950.00,
                "tx_type": "PAYMENT",
                "country": "France",
                "age": 29,
                "risk_rating": "Low",
                "hour": 9,
                "day_of_week": 1,
                "avg_amount_7d": 300.00,
                "tx_count_24h": 1,
                "risk_score": 1
            }
        ]
    }

    response = client.post("/score_batch", json=batch)
    assert response.status_code == 200

    results = response.json()
    print("\nBatch Score Response:", json.dumps(results, indent=2))

    assert isinstance(results, list)
    assert len(results) == 2
    for r in results:
        assert "risk_label" in r
