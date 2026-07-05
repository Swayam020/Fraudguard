"""Dynamic-insertion inference for the deployed HeteroGAT (Milestone 5.1).

Scores a NEW transaction by appending it as a node to the cached
transaction graph (with edges to its sender/receiver accounts), running
one full forward pass, and reading the softmax fraud probability of the
new node. The cached graph is never mutated; each request builds a
lightweight augmented view that shares the base tensors.

This works for unseen accounts because user/merchant nodes carry ONE
shared learnable embedding each (no per-node table) -- a new account is
just a fresh node index with the same embedding, so the model only sees
graph structure plus transaction features.

Feature parity with data/features.py: amount_z is standardized against
the full 200K sample's amount_log mean/std, a dataset-level stat the
pipeline never persists, so the scorer recovers it from
paysim_200k_features.parquet at startup. The per-feature train-split
standardization travels inside the checkpoint (feat_mean/feat_std
buffers) and needs nothing here.

Usage:
    python -m fraudguard.serving.inference   # scores two demo transactions
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from torch_geometric.data import HeteroData

from fraudguard.data.constants import (
    COL_AMOUNT,
    COL_NEW_BAL_DEST,
    COL_NEW_BAL_ORIG,
    COL_OLD_BAL_DEST,
    COL_OLD_BAL_ORIG,
    COL_STEP,
    COL_TYPE,
    EPSILON,
    FEAT_AMOUNT_LOG,
    TYPE_CASH_OUT,
    TYPE_TRANSFER,
)
from fraudguard.models.hetero_gat import EDGE_TYPES, HeteroGAT

REPO_ROOT = Path(__file__).resolve().parents[3]
GRAPH_PT = REPO_ROOT / "data" / "processed" / "graph" / "hetero_data.pt"
CKPT = REPO_ROOT / "data" / "processed" / "graph" / "hetero_gat_best.pt"
ACCOUNT_MAP = REPO_ROOT / "data" / "processed" / "graph" / "account_id_map.parquet"
FEATURES_PARQUET = REPO_ROOT / "data" / "processed" / "paysim_200k_features.parquet"

COL_NAME_ORIG = "nameOrig"
COL_NAME_DEST = "nameDest"

TXN_TYPES = ("PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT")

REQUIRED_FIELDS = (
    COL_STEP,
    COL_TYPE,
    COL_AMOUNT,
    COL_NAME_ORIG,
    COL_OLD_BAL_ORIG,
    COL_NEW_BAL_ORIG,
    COL_NAME_DEST,
    COL_OLD_BAL_DEST,
    COL_NEW_BAL_DEST,
)

E_SENDS = ("user", "sends", "transaction")
E_REV_SENDS = ("transaction", "rev_sends", "user")
E_RECEIVES = ("transaction", "receives", "merchant")
E_REV_RECEIVES = ("merchant", "rev_receives", "transaction")
E_PAID_TO = ("transaction", "paid_to", "user")
E_REV_PAID_TO = ("user", "rev_paid_to", "transaction")


@dataclass
class ScoreResult:
    fraud_probability: float
    known_orig: bool
    known_dest: bool
    dest_node_type: str  # "user" or "merchant"


def validate_transaction(txn: dict) -> None:
    """Raise ValueError on any input the graph schema cannot represent."""
    missing = [f for f in REQUIRED_FIELDS if f not in txn]
    if missing:
        raise ValueError(f"missing fields: {missing}")
    if txn[COL_TYPE] not in TXN_TYPES:
        raise ValueError(f"unknown type {txn[COL_TYPE]!r}; expected one of {TXN_TYPES}")
    if txn[COL_AMOUNT] < 0:
        raise ValueError("amount must be non-negative")
    if int(txn[COL_STEP]) < 1:
        raise ValueError("step must be >= 1")
    if not str(txn[COL_NAME_ORIG]).startswith("C"):
        raise ValueError(
            "nameOrig must be a customer account (C prefix); PaySim senders are never merchants"
        )
    dest = str(txn[COL_NAME_DEST])
    if not (dest.startswith("C") or dest.startswith("M")):
        raise ValueError("nameDest must start with C (customer) or M (merchant)")


def compute_features(txn: dict, amount_mean: float, amount_std: float) -> list[float]:
    """The 9 features in FEATURE_COLUMNS order, mirroring data/features.py."""
    amount = float(txn[COL_AMOUNT])
    step = int(txn[COL_STEP])
    amount_log = math.log1p(amount)
    orig_delta = float(txn[COL_OLD_BAL_ORIG]) - float(txn[COL_NEW_BAL_ORIG])
    dest_delta = float(txn[COL_NEW_BAL_DEST]) - float(txn[COL_OLD_BAL_DEST])
    return [
        amount_log,
        (amount_log - amount_mean) / (amount_std + EPSILON),
        float(step % 24),
        float(step // 24),
        1.0 if txn[COL_TYPE] == TYPE_TRANSFER else 0.0,
        1.0 if txn[COL_TYPE] == TYPE_CASH_OUT else 0.0,
        orig_delta,
        dest_delta,
        1.0 if abs(orig_delta - amount) > 0.01 else 0.0,
    ]


def _append_edge(edge_index: torch.Tensor, src: int, dst: int) -> torch.Tensor:
    extra = torch.tensor([[src], [dst]], dtype=torch.long)
    return torch.cat([edge_index, extra], dim=1)


class FraudScorer:
    """Loads graph + checkpoint once; scores transactions via node insertion."""

    def __init__(
        self,
        graph_pt: Path = GRAPH_PT,
        ckpt: Path = CKPT,
        account_map: Path = ACCOUNT_MAP,
        features_parquet: Path = FEATURES_PARQUET,
    ):
        self.data = torch.load(graph_pt, weights_only=False, map_location="cpu")
        blob = torch.load(ckpt, weights_only=False, map_location="cpu")
        self.model = HeteroGAT()
        self.model.load_state_dict(blob["state_dict"])
        self.model.eval()
        self.val_pr_auc = float(blob.get("val_pr_auc", float("nan")))

        acc = pd.read_parquet(account_map)
        users = acc[acc.node_type == "user"].reset_index(drop=True)
        merchants = acc[acc.node_type == "merchant"].reset_index(drop=True)
        self.user_local = {n: i for i, n in enumerate(users.account_name)}
        self.merch_local = {n: i for i, n in enumerate(merchants.account_name)}

        amount_log = pd.read_parquet(features_parquet, columns=[FEAT_AMOUNT_LOG])
        self.amount_mean = float(amount_log[FEAT_AMOUNT_LOG].mean())
        self.amount_std = float(amount_log[FEAT_AMOUNT_LOG].std())

    def score(self, txn: dict) -> ScoreResult:
        validate_transaction(txn)
        feats = torch.tensor(
            compute_features(txn, self.amount_mean, self.amount_std),
            dtype=torch.float,
        )
        aug, txn_idx, known_orig, known_dest, dest_type = self._insert(
            feats, str(txn[COL_NAME_ORIG]), str(txn[COL_NAME_DEST])
        )
        with torch.no_grad():
            prob = F.softmax(self.model(aug), dim=1)[txn_idx, 1].item()
        return ScoreResult(
            fraud_probability=prob,
            known_orig=known_orig,
            known_dest=known_dest,
            dest_node_type=dest_type,
        )

    def _insert(self, feats: torch.Tensor, orig: str, dest: str):
        base = self.data
        n_txn = base["transaction"].x.size(0)
        n_user = int(base["user"].num_nodes)
        n_merch = int(base["merchant"].num_nodes)
        edge = {et: base[et].edge_index for et in EDGE_TYPES}

        u = self.user_local.get(orig)
        known_orig = u is not None
        if u is None:
            u, n_user = n_user, n_user + 1
        edge[E_SENDS] = _append_edge(edge[E_SENDS], u, n_txn)
        edge[E_REV_SENDS] = _append_edge(edge[E_REV_SENDS], n_txn, u)

        if dest.startswith("M"):
            dest_type = "merchant"
            m = self.merch_local.get(dest)
            known_dest = m is not None
            if m is None:
                m, n_merch = n_merch, n_merch + 1
            edge[E_RECEIVES] = _append_edge(edge[E_RECEIVES], n_txn, m)
            edge[E_REV_RECEIVES] = _append_edge(edge[E_REV_RECEIVES], m, n_txn)
        else:
            dest_type = "user"
            if dest == orig:
                v, known_dest = u, known_orig
            else:
                v = self.user_local.get(dest)
                known_dest = v is not None
                if v is None:
                    v, n_user = n_user, n_user + 1
            edge[E_PAID_TO] = _append_edge(edge[E_PAID_TO], n_txn, v)
            edge[E_REV_PAID_TO] = _append_edge(edge[E_REV_PAID_TO], v, n_txn)

        aug = HeteroData()
        aug["transaction"].x = torch.cat([base["transaction"].x, feats.unsqueeze(0)])
        aug["user"].num_nodes = n_user
        aug["merchant"].num_nodes = n_merch
        for et, ei in edge.items():
            aug[et].edge_index = ei
        return aug, n_txn, known_orig, known_dest, dest_type


def _demo() -> int:
    import time

    scorer = FraudScorer()
    fraud_like = {
        "step": 10,
        "type": "TRANSFER",
        "amount": 850_000.0,
        "nameOrig": "C000000001",
        "oldbalanceOrg": 850_000.0,
        "newbalanceOrig": 0.0,
        "nameDest": "C000000002",
        "oldbalanceDest": 0.0,
        "newbalanceDest": 0.0,
    }
    benign = {
        "step": 10,
        "type": "PAYMENT",
        "amount": 1_500.0,
        "nameOrig": "C000000003",
        "oldbalanceOrg": 40_000.0,
        "newbalanceOrig": 38_500.0,
        "nameDest": "M000000004",
        "oldbalanceDest": 0.0,
        "newbalanceDest": 0.0,
    }
    for name, txn in [("fraud-like TRANSFER", fraud_like), ("benign PAYMENT", benign)]:
        t0 = time.perf_counter()
        r = scorer.score(txn)
        ms = (time.perf_counter() - t0) * 1000
        print(
            f"{name}: p(fraud)={r.fraud_probability:.4f}  "
            f"known_orig={r.known_orig} known_dest={r.known_dest} "
            f"dest={r.dest_node_type}  ({ms:.0f} ms)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(_demo())
