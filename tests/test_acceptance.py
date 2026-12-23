"""Acceptance checks from the brief. Run from the repository root after reproduce.sh:  python -m pytest -q tests"""
import re

import pandas as pd
import pytest

from src.data import clean_orders, read_orders, read_tickets
from src.features import build_features


def test_clean_orders():
    c = clean_orders(read_orders("data/raw/orders.csv"))
    assert len(c) == 4000 and not c.isna().any().any() and c.order_id.is_unique


def test_features():
    f = build_features(clean_orders(read_orders("data/raw/orders.csv")))
    for col in ["order_month", "order_dayofweek", "is_weekend", "delay_min", "delay_ratio", "value_per_item",
                "distance_band", "membership_level_code", "customer_id", "order_id", "refund_requested"]:
        assert col in f.columns
    assert (f.distance_band != "nan").all()
    lvl = clean_orders(read_orders("data/raw/orders.csv")).membership_level
    codes = f.groupby(lvl)["membership_level_code"].first()
    assert codes["Basic"] < codes["Silver"] < codes["Gold"]


def test_models_and_threshold(tmp_path):
    from src.predict import RISK_THRESHOLD, load_model, predict_batch, predict_one
    assert load_model("v1") is not None and load_model("v2") is not None
    report = open("docs/modelling_report.md", encoding="utf-8").read()
    assert f"Cheapest threshold: {RISK_THRESHOLD}" in report
    c = pd.read_csv("data/processed/orders_clean.csv").drop(columns=["refund_requested"]).head(20)
    csv = tmp_path / "twenty.csv"
    c.to_csv(csv, index=False)
    b = predict_batch(str(csv), None)
    for i in range(20):
        assert abs(predict_one(c.iloc[i].to_dict()) - b.refund_risk.iloc[i]) <= 1e-9


def test_clean_text_all_tickets():
    from src.text import clean_text
    for s in read_tickets("data/raw/tickets.csv").ticket_text:
        out = " ".join(clean_text(s))
        assert not re.search(r"[^a-z ]|http|www|ord\d", out), (s, out)


def test_tfidf_manual():
    import math
    from src.text import tfidf_manual
    corpus = ["refund late refund", "late order", "app crash"]
    assert abs(tfidf_manual(corpus, 0, "refund") - (2 / 3) * math.log(3 / 1)) < 1e-12


def test_classify_ticket():
    from src.text import classify_ticket
    assert classify_ticket("my order has not arrived and it is late")[0] == "late_delivery"


def test_rag():
    import numpy as np
    from sklearn.metrics.pairwise import cosine_similarity
    from src.llm import NO_ANSWER, answer, mock_llm, build_prompt
    from src.rag import OUT_OF_SCOPE, cosine_sim, read_policies, retrieve, section_chunks
    assert len(section_chunks(read_policies())) == 12
    rng = np.random.default_rng(0)
    for _ in range(20):
        a, b = rng.normal(size=384), rng.normal(size=384)
        assert abs(cosine_sim(a, b) - cosine_similarity([a], [b])[0, 0]) < 1e-6
    scores = [r["score"] for r in retrieve("refund timeline for card", k=5)]
    assert scores == sorted(scores, reverse=True)
    for q in OUT_OF_SCOPE:
        assert answer(q)["answer"] == NO_ANSWER
    p = build_prompt("q", [{"source": "P05", "text": "## P05 - X\nMoney is reversed."}], [])
    for sec in ["## Goal", "## Context", "## Constraint", "## Format", "## Example"]:
        assert sec in p
    assert mock_llm(p) == mock_llm(p) and mock_llm(p).endswith("[P05]")


@pytest.mark.parametrize("msg,delay,inr", [("ORD000266 was delivered so late, what do I get?", 104, 100),
                                           ("Order ORD000047 arrived late", 58, 50),
                                           ("ORD000009 reached after a long wait", 30, 50),
                                           ("ORD000001 was a bit late", 29, 0),
                                           ("ORD000002 was fine, just checking the status", 8, 0)])
def test_agent_compensation(msg, delay, inr):
    from src.agent import run_agent
    r = run_agent(msg)
    comp = next(t["observation"] for t in r["trace"] if t["action"] == "check_delay_compensation")
    assert comp["delay_min"] == delay and comp["compensation_inr"] == inr
    assert all({"thought", "action", "action_input", "observation"} <= set(t) for t in r["trace"])


def test_agent_validation():
    from src.agent import run_agent
    assert run_agent("Where is ORD00026?")["tools_called"] == []
    assert run_agent("   ")["tools_called"] == []
    assert run_agent("ORD999999 never reached me")["tools_called"] == ["get_order_details"]
    assert run_agent("How long does a card refund take?")["answer"].endswith("[P02]")


def test_api_rejects_invalid():
    from fastapi.testclient import TestClient
    from app import app
    c = TestClient(app)
    assert c.get("/health").status_code == 200
    assert c.post("/predict-risk", json={"order_id": "x"}).status_code == 422
    assert c.post("/triage", json={"text": "  "}).status_code == 422
    assert c.post("/ask", json={"message": "hi"}).status_code == 422
    assert c.post("/ask", json={"message": "How do I change my registered mobile number?", "session_id": "t1"}).status_code == 200
