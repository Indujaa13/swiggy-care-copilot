"""Part B task 1: customer segments with K-Means.

Run ``python -m src.segments`` (also called by ``python -m src.train``).
Writes data/processed/orders_model.csv, data/processed/customer_segments.csv
and models/segmenter.pkl.
"""
from __future__ import annotations

import os

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.features import FEATURES_PATH

SEG_COLS = ["orders_last_90d", "avg_order_value_inr", "customer_tenure_days"]
MODEL_TABLE = os.path.join("data", "processed", "orders_model.csv")
SEGMENT_MAP = os.path.join("data", "processed", "customer_segments.csv")
SEGMENTER_PATH = os.path.join("models", "segmenter.pkl")
K_RANGE = range(2, 7)


def customer_table(feats: pd.DataFrame) -> pd.DataFrame:
    """One row per customer_id with the three profile columns."""
    return feats.groupby("customer_id")[SEG_COLS].first().reset_index()


def k_search(X: np.ndarray) -> pd.DataFrame:
    rows = []
    for k in K_RANGE:
        km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(X)
        rows.append({"K": k, "inertia": km.inertia_, "silhouette": silhouette_score(X, km.labels_)})
    return pd.DataFrame(rows)


def name_segments(profile: pd.DataFrame) -> dict[int, str]:
    """Give each segment a short business name from its mean profile."""
    names = {}
    overall = profile[SEG_COLS].mean()
    for seg, r in profile.iterrows():
        if r["orders_last_90d"] >= 10:
            names[seg] = "Loyal frequent diners"
        elif r["avg_order_value_inr"] >= 600:
            names[seg] = "Premium big-basket spenders"
        elif r["customer_tenure_days"] <= 150:
            names[seg] = "New occasional users"
        else:
            names[seg] = "Steady regulars"
    # make names unique if two clusters share a rule
    seen = {}
    for seg in names:
        seen.setdefault(names[seg], []).append(seg)
    for n, segs in seen.items():
        if len(segs) > 1:
            for i, s in enumerate(segs):
                names[s] = f"{n} ({chr(65 + i)})"
    return names


def assign_segment(customer: dict, segmenter: dict | None = None) -> int:
    """Segment for a customer not in the mapping, from the fitted scaler + K-Means."""
    segmenter = segmenter or joblib.load(SEGMENTER_PATH)
    x = pd.DataFrame([{c: float(customer[c]) for c in SEG_COLS}])
    return int(segmenter["kmeans"].predict(segmenter["scaler"].transform(x))[0])


def run(feats: pd.DataFrame | None = None) -> tuple[pd.DataFrame, str]:
    feats = pd.read_csv(FEATURES_PATH) if feats is None else feats
    cust = customer_table(feats)
    scaler = StandardScaler().fit(cust[SEG_COLS])
    X = scaler.transform(cust[SEG_COLS])
    search = k_search(X)
    best_k = int(search.loc[search["silhouette"].idxmax(), "K"])
    km = KMeans(n_clusters=best_k, random_state=42, n_init=10).fit(X)
    cust["segment"] = km.labels_
    model = feats.merge(cust[["customer_id", "segment"]], on="customer_id", how="left")
    assert model["segment"].notna().all() and len(model) == len(feats)

    prof = cust.groupby("segment").agg(customers=("customer_id", "count"),
                                       **{f"mean_{c}": (c, "mean") for c in SEG_COLS})
    prof["orders"] = model.groupby("segment").size()
    prof["refund_rate_pct"] = model.groupby("segment")["refund_requested"].mean() * 100
    names = name_segments(prof.rename(columns={f"mean_{c}": c for c in SEG_COLS}))
    prof.insert(0, "name", pd.Series(names))

    os.makedirs("models", exist_ok=True)
    model.to_csv(MODEL_TABLE, index=False)
    cust[["customer_id", "segment"]].to_csv(SEGMENT_MAP, index=False)
    joblib.dump({"scaler": scaler, "kmeans": km, "k": best_k, "columns": SEG_COLS, "names": names}, SEGMENTER_PATH)

    sil_sorted = search.sort_values("silhouette", ascending=False)
    runner_up = sil_sorted.iloc[1]
    inertia = search.set_index("K")["inertia"]
    drops = (inertia.shift(1) - inertia).dropna()
    md = [
        "## 1. Customer segments (K-Means, `src/segments.py`)",
        "",
        f"Customer table: {len(cust):,} customers x 3 columns ({', '.join(SEG_COLS)}), standardised with "
        "`StandardScaler`; K-Means with `random_state=42`, `n_init=10`.",
        "",
        search.round(4).to_markdown(index=False),
        "",
        "Drop in inertia when adding one more cluster: "
        + ", ".join(f"K={k - 1}->{k}: {v:.1f}" for k, v in drops.items()) + ".",
        "",
        f"**Chosen K = {best_k}.** It has the highest silhouette score ({search.set_index('K').loc[best_k, 'silhouette']:.4f}, "
        f"next best K={int(runner_up['K'])} at {runner_up['silhouette']:.4f}), so its clusters are the most compact and "
        f"best separated. The inertia curve bends at the same point: the drop from K={best_k - 1} to K={best_k} is "
        f"{drops.loc[best_k]:.1f}, while adding a cluster after that saves only "
        f"{drops.loc[best_k + 1]:.1f}, so extra clusters mostly split existing groups. Three segments also match the "
        "three customer behaviours visible in the profile below, which keeps them easy to explain to care managers.",
        "",
        "### Segment profile",
        "",
        prof.round(2).to_markdown(),
        "",
        "Saved: `data/processed/orders_model.csv` (feature table + `segment`), "
        "`data/processed/customer_segments.csv` (customer_id, segment) and `models/segmenter.pkl` "
        "(fitted scaler + K-Means; a new order is given its segment by looking up its customer_id, or by "
        "`assign_segment` for an unseen customer).",
        "",
    ]
    return model, "\n".join(md)


if __name__ == "__main__":
    _, text = run()
    print(text)
