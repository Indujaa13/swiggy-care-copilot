"""Part E: the four agent tools. Each returns a dictionary and never raises on bad input."""
from __future__ import annotations

import functools
import re

import pandas as pd

from src.data import CLEAN_ORDERS

ORDER_ID_RE = re.compile(r"^ORD\d{6}$")
P01_RULES = [(60, 100), (30, 50)]  # (minimum delay in minutes, INR credit), from policy P01


@functools.lru_cache(maxsize=1)
def _orders() -> pd.DataFrame:
    return pd.read_csv(CLEAN_ORDERS).set_index("order_id")


def _validate(order_id) -> dict | None:
    if not isinstance(order_id, str) or not ORDER_ID_RE.fullmatch(order_id.strip()):
        return {"error": f"malformed order ID {order_id!r}: expected ORD followed by exactly six digits"}
    if order_id.strip() not in _orders().index:
        return {"error": f"order {order_id} not found"}
    return None


def get_order_details(order_id: str) -> dict:
    """Look an order up in data/processed/orders_clean.csv.

    Returns order_id, city, payment_mode, promised_eta_min, actual_delivery_min, delay_min,
    order_value_inr and membership_level, or {"error": ...} if the ID is malformed or not found.
    """
    err = _validate(order_id)
    if err:
        return err
    r = _orders().loc[order_id.strip()]
    return {"order_id": order_id.strip(), "city": r["city"], "payment_mode": r["payment_mode"],
            "promised_eta_min": int(r["promised_eta_min"]), "actual_delivery_min": int(r["actual_delivery_min"]),
            "delay_min": int(r["actual_delivery_min"] - r["promised_eta_min"]),
            "order_value_inr": int(r["order_value_inr"]), "membership_level": r["membership_level"]}


def compensation_for_delay(delay_min: int) -> int:
    """P01 exactly: 60+ minutes late -> INR 100, 30+ minutes -> INR 50, otherwise INR 0."""
    for limit, inr in P01_RULES:
        if delay_min >= limit:
            return inr
    return 0


def check_delay_compensation(order_id: str) -> dict:
    """Apply policy P01 to an order: returns order_id, delay_min, compensation_inr and policy_id (or an error)."""
    d = get_order_details(order_id)
    if "error" in d:
        return d
    return {"order_id": d["order_id"], "delay_min": d["delay_min"],
            "compensation_inr": compensation_for_delay(d["delay_min"]), "policy_id": "P01"}


def predict_refund_risk(order_id: str) -> dict:
    """Build the order's features with the Part A functions, score it with models/model_v2.pkl and
    return the risk probability and whether it is at or above RISK_THRESHOLD (or an error)."""
    err = _validate(order_id)
    if err:
        return err
    from src.predict import MODEL_VERSION, RISK_THRESHOLD, predict_one
    row = _orders().loc[order_id.strip()].to_dict()
    row["order_id"] = order_id.strip()
    p = predict_one(row, version="v2")
    return {"order_id": order_id.strip(), "risk_probability": round(p, 4), "is_high_risk": bool(p >= RISK_THRESHOLD),
            "threshold": RISK_THRESHOLD, "model_version": MODEL_VERSION}


def search_policy(query: str) -> dict:
    """Retrieve the top-3 policy chunks for a question (Part D retrieval)."""
    from src.rag import retrieve
    if not isinstance(query, str) or not query.strip():
        return {"error": "empty query"}
    hits = retrieve(query, k=3)
    return {"query": query, "results": [{"policy_id": h["id"], "score": round(h["score"], 4), "text": h["text"]}
                                        for h in hits]}


TOOLS = {f.__name__: f for f in [get_order_details, check_delay_compensation, predict_refund_risk, search_policy]}
