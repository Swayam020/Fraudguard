"""Streamlit dashboard for the FraudGuard scoring API (Milestone 6.1).

A thin client over the FastAPI service (fraudguard.serving.app): lets a
user fill in a PaySim-style transaction, POST it to /score, and see the
GNN's fraud probability plus graph-context (known accounts, dest type).
Talks to the API over HTTP rather than importing FraudScorer directly,
so this stays deployable as a separate service pointed at any API URL.

Run locally (with the API already running on :8000):
    streamlit run dashboard/app.py
"""

from __future__ import annotations

import os
from datetime import datetime, timezone

import httpx
import streamlit as st

API_URL = os.environ.get("FRAUDGUARD_API_URL", "http://localhost:8000")

PRESETS = {
    "Fraud-like TRANSFER": {
        "step": 10,
        "type": "TRANSFER",
        "amount": 850_000.0,
        "nameOrig": "C000000001",
        "oldbalanceOrg": 850_000.0,
        "newbalanceOrig": 0.0,
        "nameDest": "C000000002",
        "oldbalanceDest": 0.0,
        "newbalanceDest": 0.0,
    },
    "Benign PAYMENT": {
        "step": 10,
        "type": "PAYMENT",
        "amount": 1_500.0,
        "nameOrig": "C000000003",
        "oldbalanceOrg": 40_000.0,
        "newbalanceOrig": 38_500.0,
        "nameDest": "M000000004",
        "oldbalanceDest": 0.0,
        "newbalanceDest": 0.0,
    },
}

st.set_page_config(page_title="FraudGuard", page_icon="\U0001f6e1️", layout="centered")
st.title("FraudGuard")
st.caption("Fraud scoring via a heterogeneous GAT over the PaySim transaction graph.")

if "history" not in st.session_state:
    st.session_state.history = []
if "preset" not in st.session_state:
    st.session_state.preset = PRESETS["Benign PAYMENT"]

with st.sidebar:
    st.subheader("API")
    st.text(API_URL)
    try:
        health = httpx.get(f"{API_URL}/health", timeout=5.0).json()
        st.success("Service up")
        st.metric("Deployed val PR-AUC", f"{health['val_pr_auc']:.4f}")
    except httpx.HTTPError as exc:
        st.error(f"Service unreachable: {exc}")

    st.subheader("Presets")
    for name, txn in PRESETS.items():
        if st.button(name, width="stretch"):
            st.session_state.preset = txn

preset = st.session_state.preset

with st.form("score_form"):
    col1, col2 = st.columns(2)
    with col1:
        step = st.number_input("step (hour)", min_value=1, value=preset["step"])
        txn_type = st.selectbox(
            "type",
            ["PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT"],
            index=["PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT"].index(preset["type"]),
        )
        amount = st.number_input("amount", min_value=0.0, value=preset["amount"])
        name_orig = st.text_input("nameOrig (C-prefix)", value=preset["nameOrig"])
        old_bal_orig = st.number_input("oldbalanceOrg", value=preset["oldbalanceOrg"])
        new_bal_orig = st.number_input("newbalanceOrig", value=preset["newbalanceOrig"])
    with col2:
        name_dest = st.text_input("nameDest (C or M prefix)", value=preset["nameDest"])
        old_bal_dest = st.number_input("oldbalanceDest", value=preset["oldbalanceDest"])
        new_bal_dest = st.number_input("newbalanceDest", value=preset["newbalanceDest"])

    submitted = st.form_submit_button("Score transaction", width="stretch")

if submitted:
    payload = {
        "step": int(step),
        "type": txn_type,
        "amount": amount,
        "nameOrig": name_orig,
        "oldbalanceOrg": old_bal_orig,
        "newbalanceOrig": new_bal_orig,
        "nameDest": name_dest,
        "oldbalanceDest": old_bal_dest,
        "newbalanceDest": new_bal_dest,
    }
    try:
        resp = httpx.post(f"{API_URL}/score", json=payload, timeout=15.0)
        resp.raise_for_status()
        result = resp.json()
    except httpx.HTTPStatusError as exc:
        st.error(f"Rejected ({exc.response.status_code}): {exc.response.json().get('detail')}")
    except httpx.HTTPError as exc:
        st.error(f"Request failed: {exc}")
    else:
        prob = result["fraud_probability"]
        verdict = "FRAUD" if prob >= 0.5 else "legitimate"
        st.metric("Fraud probability", f"{prob:.4f}", delta=verdict, delta_color="inverse")
        c1, c2, c3 = st.columns(3)
        c1.metric("Known sender", "yes" if result["known_orig"] else "new")
        c2.metric("Known receiver", "yes" if result["known_dest"] else "new")
        c3.metric("Receiver type", result["dest_node_type"])

        st.session_state.history.insert(
            0,
            {
                "time": datetime.now(timezone.utc).strftime("%H:%M:%S"),
                "type": txn_type,
                "amount": amount,
                "fraud_probability": prob,
                "verdict": verdict,
            },
        )

if st.session_state.history:
    st.subheader("Session history")
    st.dataframe(st.session_state.history, width="stretch", hide_index=True)
