"""Parts B and F: loading the refund-risk models and scoring orders.

* ``load_model(version)`` loads ``models/model_v1.pkl`` or ``models/model_v2.pkl``.
* ``predict_one(order_dict)`` scores one cleaned order (real-time path).
* ``predict_batch(input_csv, output_csv)`` scores a whole file (batch path).

Both paths share ``_feature_matrix`` so their probabilities are identical.
"""
from __future__ import annotations

import functools
import os

import joblib
import numpy as np
import pandas as pd

from src.features import build_features
from src.segments import SEGMENT_MAP, SEGMENTER_PATH, SEG_COLS

# Cheapest threshold from the cost table in docs/modelling_report.md (Part B task 6).
# This line is rewritten by ``python -m src.train``.
RISK_THRESHOLD = 0.2

MODEL_VERSION = "v2"
MODEL_FILES = {"v1": os.path.join("models", "model_v1.pkl"), "v2": os.path.join("models", "model_v2.pkl")}
# 1.5 x IQR fences of order_value_inr on the cleaned data (docs/data_audit.md); used only when
# an incoming order does not carry is_high_value_order.
HIGH_VALUE_FENCES = (-31.0, 705.0)
N_SEGMENTS = 3


@functools.lru_cache(maxsize=4)
def load_model(version: str = MODEL_VERSION):
    """Load a serialized model by version name ("v1" or "v2")."""
    if version not in MODEL_FILES:
        raise ValueError(f"unknown model version {version!r}; use one of {sorted(MODEL_FILES)}")
    return joblib.load(MODEL_FILES[version])


@functools.lru_cache(maxsize=1)
def _segment_lookup() -> dict:
    m = pd.read_csv(SEGMENT_MAP)
    return dict(zip(m["customer_id"], m["segment"].astype(int)))


@functools.lru_cache(maxsize=1)
def _segmenter() -> dict:
    return joblib.load(SEGMENTER_PATH)


def attach_segment(feats: pd.DataFrame) -> pd.DataFrame:
    """Add the ``segment`` column by customer_id lookup (K-Means fallback for unseen customers)."""
    lookup = _segment_lookup()
    seg = feats["customer_id"].map(lookup)
    missing = seg.isna()
    if missing.any():
        s = _segmenter()
        X = s["scaler"].transform(feats.loc[missing, SEG_COLS].astype(float))
        seg.loc[missing] = s["kmeans"].predict(X)
    out = feats.copy()
    out["segment"] = seg.astype(int)
    return out


def model_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Turn the segment-joined feature table into the model's numeric input matrix."""
    X = df.drop(columns=[c for c in ["order_id", "customer_id", "refund_requested", "distance_band", "segment"]
                         if c in df.columns])
    for k in range(N_SEGMENTS):
        X[f"segment_{k}"] = (df["segment"] == k).astype(int)
    return X.astype(float)


def _prepare_orders(orders: pd.DataFrame) -> pd.DataFrame:
    orders = orders.copy()
    if "is_high_value_order" not in orders.columns:
        lo, hi = HIGH_VALUE_FENCES
        orders["is_high_value_order"] = (orders["order_value_inr"] < lo) | (orders["order_value_inr"] > hi)
    if orders["is_high_value_order"].dtype == object:
        orders["is_high_value_order"] = orders["is_high_value_order"].astype(str).str.lower().eq("true")
    return orders


def _feature_matrix(orders: pd.DataFrame, model) -> pd.DataFrame:
    feats = attach_segment(build_features(_prepare_orders(orders)))
    X = model_matrix(feats)
    return X[list(model.feature_names_in_)]


def predict_proba_frame(orders: pd.DataFrame, version: str = MODEL_VERSION) -> np.ndarray:
    model = load_model(version)
    return model.predict_proba(_feature_matrix(orders, model))[:, 1]


def predict_one(order_dict: dict, version: str = MODEL_VERSION) -> float:
    """Return the refund-risk probability of one cleaned order (all columns except refund_requested)."""
    row = pd.DataFrame([{k: v for k, v in order_dict.items() if k != "refund_requested"}])
    return float(predict_proba_frame(row, version)[0])


def predict_batch(input_csv: str, output_csv: str, version: str = MODEL_VERSION) -> pd.DataFrame:
    """Score every order in ``input_csv``; write order_id, probability and flag to ``output_csv``.

    Returns the same DataFrame (probabilities in memory, before any CSV round-trip).
    """
    orders = pd.read_csv(input_csv)
    orders = orders.drop(columns=[c for c in ["refund_requested"] if c in orders.columns])
    proba = predict_proba_frame(orders, version)
    out = pd.DataFrame({"order_id": orders["order_id"], "refund_risk": proba,
                        "is_risky": proba >= RISK_THRESHOLD})
    if output_csv:
        os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
        out.to_csv(output_csv, index=False, float_format="%.12f")
    return out
