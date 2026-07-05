"""FastAPI service exposing the dynamic-insertion GNN scorer (Milestone 5.2).

Endpoints:
    GET  /health  -> service status + deployed checkpoint's val PR-AUC
    POST /score   -> fraud probability for one raw PaySim-style transaction

The FraudScorer (graph + checkpoint + account maps, ~1 GB RAM) is loaded
once at startup via the lifespan hook, not per request. Pydantic handles
type/range validation; graph-schema rules (C/M account prefixes) stay in
inference.validate_transaction and surface as HTTP 422.

Run locally:
    uvicorn fraudguard.serving.app:app --host 0.0.0.0 --port 8000
or:
    python -m fraudguard.serving.app
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from fraudguard.serving.inference import FraudScorer


class TransactionRequest(BaseModel):
    step: int = Field(ge=1, description="PaySim time step (1 step = 1 hour)")
    type: Literal["PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT"]
    amount: float = Field(ge=0)
    nameOrig: str = Field(min_length=2, description="Sender account (C prefix)")
    oldbalanceOrg: float
    newbalanceOrig: float
    nameDest: str = Field(min_length=2, description="Receiver account (C or M prefix)")
    oldbalanceDest: float
    newbalanceDest: float


class ScoreResponse(BaseModel):
    fraud_probability: float
    known_orig: bool
    known_dest: bool
    dest_node_type: Literal["user", "merchant"]
    model: str = "hetero_gat"


class HealthResponse(BaseModel):
    status: Literal["ok"]
    model: str = "hetero_gat"
    val_pr_auc: float


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.scorer = FraudScorer()
    yield
    app.state.scorer = None


app = FastAPI(
    title="FraudGuard",
    description="Fraud scoring via a heterogeneous GAT over the PaySim transaction graph.",
    version="0.5.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok", val_pr_auc=app.state.scorer.val_pr_auc)


@app.post("/score", response_model=ScoreResponse)
def score(txn: TransactionRequest) -> ScoreResponse:
    try:
        result = app.state.scorer.score(txn.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return ScoreResponse(
        fraud_probability=result.fraud_probability,
        known_orig=result.known_orig,
        known_dest=result.known_dest,
        dest_node_type=result.dest_node_type,
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
