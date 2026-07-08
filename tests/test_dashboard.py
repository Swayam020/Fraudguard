"""Tests for the Streamlit dashboard (Milestone 6.1).

Uses streamlit.testing.v1.AppTest to run the script in-process and
monkeypatches the module-level `httpx` calls, so these are pure UI/glue
tests decoupled from the FastAPI service and GNN artifacts (unlike
test_app.py, nothing here is skipped on a fresh checkout).
"""

from pathlib import Path

import httpx
import pytest
from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "dashboard" / "app.py")

HEALTH_OK = {"status": "ok", "model": "hetero_gat", "val_pr_auc": 0.5127}

SCORE_OK = {
    "fraud_probability": 0.9894,
    "known_orig": False,
    "known_dest": False,
    "dest_node_type": "user",
    "model": "hetero_gat",
}


class FakeResponse:
    def __init__(self, json_body, status_code=200):
        self._json = json_body
        self.status_code = status_code

    def json(self):
        return self._json

    def raise_for_status(self):
        if self.status_code >= 400:
            raise httpx.HTTPStatusError("error", request=None, response=self)


@pytest.fixture(autouse=True)
def stub_health(monkeypatch):
    monkeypatch.setattr(httpx, "get", lambda *a, **k: FakeResponse(HEALTH_OK))


def run_app():
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=15)
    return at


class TestHealthSidebar:
    def test_shows_service_up(self):
        at = run_app()
        assert not at.exception
        assert any("Service up" in s.value for s in at.success)
        assert any(m.label == "Deployed val PR-AUC" for m in at.metric)

    def test_shows_error_when_unreachable(self, monkeypatch):
        def raise_connect_error(*a, **k):
            raise httpx.ConnectError("connection refused")

        monkeypatch.setattr(httpx, "get", raise_connect_error)
        at = run_app()
        assert not at.exception
        assert any("unreachable" in s.value for s in at.error)


class TestScoreFlow:
    def test_preset_and_submit_scores_transaction(self, monkeypatch):
        monkeypatch.setattr(httpx, "post", lambda *a, **k: FakeResponse(SCORE_OK))
        at = run_app()

        fraud_preset_btn = next(b for b in at.button if b.label == "Fraud-like TRANSFER")
        fraud_preset_btn.click().run(timeout=15)
        submit_btn = next(b for b in at.button if b.label == "Score transaction")
        submit_btn.click().run(timeout=15)

        assert not at.exception
        prob_metric = next(m for m in at.metric if m.label == "Fraud probability")
        assert prob_metric.value == "0.9894"
        assert prob_metric.delta == "FRAUD"
        assert len(at.dataframe) == 1
        assert at.dataframe[0].value.iloc[0]["verdict"] == "FRAUD"

    def test_rejected_transaction_shows_error(self, monkeypatch):
        def fake_post(*a, **k):
            return FakeResponse({"detail": "nameOrig must be a customer account"}, 422)

        monkeypatch.setattr(httpx, "post", fake_post)
        at = run_app()

        submit_btn = next(b for b in at.button if b.label == "Score transaction")
        submit_btn.click().run(timeout=15)

        assert not at.exception
        assert any("Rejected" in e.value for e in at.error)
