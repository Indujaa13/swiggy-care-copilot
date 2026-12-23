"""Part A: feature engineering on cleaned orders.

Run ``python -m src.features`` to write ``data/processed/orders_features.csv``.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from src.data import CLEAN_ORDERS

FEATURES_PATH = os.path.join("data", "processed", "orders_features.csv")

DISTANCE_EDGES = [0, 2, 4, 6, 9, 15]
DISTANCE_LABELS = ["0-2 km", "2-4 km", "4-6 km", "6-9 km", "9-15 km"]
MEMBERSHIP_ORDER = {"Basic": 0, "Silver": 1, "Gold": 2}

# Fixed category lists so one order produces exactly the same one-hot columns as the full table.
NOMINAL = {
    "city_tier": ["Metro", "Tier-2"],
    "cuisine_category": ["Biryani", "Chinese", "Desserts", "Fast Food", "North Indian", "South Indian"],
    "payment_mode": ["Card", "Cash on Delivery", "UPI", "Wallet"],
    "weather": ["Clear", "Rain"],
}

NUMERIC_KEEP = ["order_hour", "items_count", "order_value_inr", "delivery_distance_km", "promised_eta_min",
                "actual_delivery_min", "restaurant_rating", "customer_age", "customer_tenure_days",
                "orders_last_90d", "avg_order_value_inr"]


def _parse_dates(s: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(s):
        return s
    s = s.astype(str)
    iso = pd.to_datetime(s, format="%Y-%m-%d", errors="coerce")
    dmy = pd.to_datetime(s, format="%d-%m-%Y", errors="coerce")
    return iso.fillna(dmy)


def one_hot(df: pd.DataFrame, col: str, categories: list[str]) -> pd.DataFrame:
    """One-hot encode ``col`` against a fixed category list (int 0/1 columns)."""
    safe = lambda c: c.replace(" ", "_").replace("-", "_")
    return pd.DataFrame({f"{col}_{safe(c)}": (df[col] == c).astype(int) for c in categories}, index=df.index)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build the model feature table from cleaned orders (no scaling here)."""
    df = df.copy()
    date = _parse_dates(df["order_date"])
    out = pd.DataFrame(index=df.index)
    out["order_id"] = df["order_id"]
    out["customer_id"] = df["customer_id"]
    for c in NUMERIC_KEEP:
        out[c] = df[c].astype(float)
    out["is_high_value_order"] = df["is_high_value_order"].astype(bool).astype(int)
    # date-time features
    out["order_month"] = date.dt.month
    out["order_dayofweek"] = date.dt.dayofweek
    out["is_weekend"] = (out["order_dayofweek"] >= 5).astype(int)
    # derived features
    out["delay_min"] = df["actual_delivery_min"] - df["promised_eta_min"]
    out["delay_ratio"] = out["delay_min"] / df["promised_eta_min"]
    out["value_per_item"] = df["order_value_inr"] / df["items_count"]
    # binned distance (manual edges, left-closed)
    out["distance_band"] = pd.cut(df["delivery_distance_km"], bins=DISTANCE_EDGES, labels=DISTANCE_LABELS,
                                  right=False).astype(str)
    out["distance_band_code"] = out["distance_band"].map({l: i for i, l in enumerate(DISTANCE_LABELS)})
    # ordinal membership
    out["membership_level_code"] = df["membership_level"].map(MEMBERSHIP_ORDER).astype(int)
    # one-hot nominal columns
    for col, cats in NOMINAL.items():
        out = pd.concat([out, one_hot(df, col, cats)], axis=1)
    if "refund_requested" in df.columns:
        out["refund_requested"] = df["refund_requested"].astype(int)
    return out


def main() -> None:
    clean = pd.read_csv(CLEAN_ORDERS)
    feats = build_features(clean)
    feats.to_csv(FEATURES_PATH, index=False)
    print("features shape:", feats.shape, "distance_band missing:", int((feats["distance_band"] == "nan").sum()))
    print(list(feats.columns))


if __name__ == "__main__":
    main()
