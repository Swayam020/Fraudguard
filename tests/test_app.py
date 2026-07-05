"""Tests for the FastAPI scoring service (Milestone 5.2)."""

import pytest
from fastapi.testclient import TestClient

from fraudguard.serving import inference
from fraudguard.serving.app import app

ARTIFACTS = [
    inference.GRAPH_PT,
    inference.CKPT,
    inference.ACCOUNT_MAP,
    inference.FEATURES_PARQUET,
]

pytestmark = pytest.mark.skipif(
    not all(p.exists() for p in ARTIFACTS),
    reason="graph/checkpoint artifacts not built",
)


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:  # context manager triggers lifespan
        yield c


def make_payload(**overrides):
    payload = {
        "step": 10,
        "type": "TRANSFER",
        "amount": 1000.0,
        "nameOrig": "C111",
        "oldbalanceOrg": 1000.0,
        "newbalanceOrig": 0.0,
        "nameDest": "C222",
        "oldbalanceDest": 0.0,
        "newbalanceDest": 1000.0,
    }
    payload.update(overrides)
    return payload


class TestHealth:
    def test_ok(self, client):
        r = client.get("/health")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "ok"
        assert body["model"] == "hetero_gat"
        assert 0.0 <= body["val_pr_auc"] <= 1.0


class TestScore:
    def test_scores_transaction(self, client):
        r = client.post("/score", json=make_payload())
        assert r.status_code == 200
        body = r.json()
        assert 0.0 <= body["fraud_probability"] <= 1.0
        assert body["dest_node_type"] == "user"
        assert body["model"] == "hetero_gat"
        assert body["known_orig"] is False

    def test_merchant_destination(self, client):
        r = client.post("/score", json=make_payload(type="PAYMENT", nameDest="M999"))
        assert r.status_code == 200
        assert r.json()["dest_node_type"] == "merchant"

    def test_missing_field_rejected(self, client):
        payload = make_payload()
        del payload["amount"]
        assert client.post("/score", json=payload).status_code == 422

    def test_bad_type_rejected(self, client):
        assert client.post("/score", json=make_payload(type="WIRE")).status_code == 422

    def test_negative_amount_rejected(self, client):
        assert client.post("/score", json=make_payload(amount=-1.0)).status_code == 422

    def test_merchant_sender_rejected(self, client):
        r = client.post("/score", json=make_payload(nameOrig="M111"))
        assert r.status_code == 422
        assert "nameOrig" in r.json()["detail"]

    def test_bad_dest_prefix_rejected(self, client):
        r = client.post("/score", json=make_payload(nameDest="X222"))
        assert r.status_code == 422

    def test_deterministic_across_requests(self, client):
        p1 = client.post("/score", json=make_payload()).json()["fraud_probability"]
        p2 = client.post("/score", json=make_payload()).json()["fraud_probability"]
        assert p1 == p2
