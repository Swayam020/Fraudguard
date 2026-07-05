"""Tests for dynamic-insertion inference (Milestone 5.1)."""

import math

import pytest

from fraudguard.serving import inference
from fraudguard.serving.inference import (
    FraudScorer,
    compute_features,
    validate_transaction,
)


def make_txn(**overrides):
    txn = {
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
    txn.update(overrides)
    return txn


class TestValidation:
    def test_valid_passes(self):
        validate_transaction(make_txn())

    def test_missing_field(self):
        txn = make_txn()
        del txn["amount"]
        with pytest.raises(ValueError, match="missing"):
            validate_transaction(txn)

    def test_bad_type(self):
        with pytest.raises(ValueError, match="unknown type"):
            validate_transaction(make_txn(type="WIRE"))

    def test_negative_amount(self):
        with pytest.raises(ValueError, match="non-negative"):
            validate_transaction(make_txn(amount=-5.0))

    def test_step_below_one(self):
        with pytest.raises(ValueError, match="step"):
            validate_transaction(make_txn(step=0))

    def test_merchant_sender_rejected(self):
        with pytest.raises(ValueError, match="nameOrig"):
            validate_transaction(make_txn(nameOrig="M111"))

    def test_bad_dest_prefix(self):
        with pytest.raises(ValueError, match="nameDest"):
            validate_transaction(make_txn(nameDest="X222"))


class TestComputeFeatures:
    def test_transfer_with_clean_balance(self):
        feats = compute_features(make_txn(step=30), amount_mean=0.0, amount_std=1.0)
        amount_log = math.log1p(1000.0)
        assert feats[0] == pytest.approx(amount_log)
        assert feats[1] == pytest.approx(amount_log / (1.0 + 1e-9))
        assert feats[2] == 6.0  # 30 % 24
        assert feats[3] == 1.0  # 30 // 24
        assert feats[4] == 1.0  # is_transfer
        assert feats[5] == 0.0  # is_cashout
        assert feats[6] == pytest.approx(1000.0)  # orig delta
        assert feats[7] == pytest.approx(1000.0)  # dest delta
        assert feats[8] == 0.0  # delta matches amount

    def test_balance_mismatch_flagged(self):
        txn = make_txn(oldbalanceOrg=500.0, newbalanceOrig=500.0)  # sender unchanged
        feats = compute_features(txn, amount_mean=0.0, amount_std=1.0)
        assert feats[8] == 1.0

    def test_cashout_flags(self):
        feats = compute_features(make_txn(type="CASH_OUT"), 0.0, 1.0)
        assert feats[4] == 0.0
        assert feats[5] == 1.0

    def test_amount_z_uses_stats(self):
        feats = compute_features(make_txn(), amount_mean=5.0, amount_std=2.0)
        expected = (math.log1p(1000.0) - 5.0) / (2.0 + 1e-9)
        assert feats[1] == pytest.approx(expected)


ARTIFACTS = [
    inference.GRAPH_PT,
    inference.CKPT,
    inference.ACCOUNT_MAP,
    inference.FEATURES_PARQUET,
]

needs_artifacts = pytest.mark.skipif(
    not all(p.exists() for p in ARTIFACTS),
    reason="graph/checkpoint artifacts not built",
)


@pytest.fixture(scope="module")
def scorer():
    return FraudScorer()


@needs_artifacts
class TestFraudScorer:
    def test_scores_unseen_accounts(self, scorer):
        r = scorer.score(make_txn(nameOrig="C_new_1", nameDest="C_new_2"))
        assert 0.0 <= r.fraud_probability <= 1.0
        assert not r.known_orig
        assert not r.known_dest
        assert r.dest_node_type == "user"

    def test_scores_known_accounts(self, scorer):
        orig = next(iter(scorer.user_local))
        dest = next(iter(scorer.merch_local))
        r = scorer.score(make_txn(type="PAYMENT", nameOrig=orig, nameDest=dest))
        assert 0.0 <= r.fraud_probability <= 1.0
        assert r.known_orig
        assert r.known_dest
        assert r.dest_node_type == "merchant"

    def test_deterministic(self, scorer):
        txn = make_txn()
        p1 = scorer.score(txn).fraud_probability
        p2 = scorer.score(txn).fraud_probability
        assert p1 == p2

    def test_base_graph_not_mutated(self, scorer):
        base = scorer.data
        n_txn = base["transaction"].x.size(0)
        edge_counts = {et: base[et].edge_index.size(1) for et in base.edge_index_dict}
        scorer.score(make_txn())
        scorer.score(make_txn(nameDest="M_new_9"))
        assert base["transaction"].x.size(0) == n_txn
        for et, n in edge_counts.items():
            assert base[et].edge_index.size(1) == n

    def test_self_transfer_unseen_account_shares_node(self, scorer):
        r = scorer.score(make_txn(nameOrig="C_same", nameDest="C_same"))
        assert 0.0 <= r.fraud_probability <= 1.0

    def test_rejects_invalid(self, scorer):
        with pytest.raises(ValueError):
            scorer.score(make_txn(type="WIRE"))

    def test_amount_stats_recovered(self, scorer):
        # amount_log of PaySim amounts is positive with non-trivial spread
        assert scorer.amount_mean > 0.0
        assert scorer.amount_std > 0.0
