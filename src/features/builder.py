"""Customer-level feature engineering with strict point-in-time discipline.

Every feature uses only transactions with ``invoice_date < cutoff``. Labels use the window
``[cutoff, cutoff + horizon)``. Leakage is unit-tested in ``tests/test_features.py``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.constants import (
    CATEGORIES,
    CATEGORY_KEYWORDS,
    COUNTRY_FEATURES,
    FEATURE_COLUMNS,
    TOP_COUNTRIES,
)


def assign_category(description: str) -> str:
    """Keyword-based product category from a (cleaned, upper-case) description."""
    text = str(description).upper()
    for cat, words in CATEGORY_KEYWORDS.items():
        if any(w in text for w in words):
            return cat
    return "other"


def point_in_time(tx: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Customer-level transactions strictly before ``cutoff`` (the only data features may see)."""
    sub = tx[(tx["invoice_date"] < cutoff) & tx["customer_id"].notna()].copy()
    if len(sub) and sub["invoice_date"].max() >= cutoff:  # defensive; should be impossible
        raise AssertionError("Point-in-time filter leaked post-cutoff data")
    sub["customer_id"] = sub["customer_id"].astype(int)
    return sub


def _percentile_rank(s: pd.Series) -> pd.Series:
    return s.rank(pct=True, method="average")


def build_customer_features(tx: pd.DataFrame, cutoff: str | pd.Timestamp) -> pd.DataFrame:
    """Compute the customer feature table as of ``cutoff`` (index = customer_id)."""
    cutoff = pd.Timestamp(cutoff)
    hist = point_in_time(tx, cutoff)
    purchases = hist[~hist["is_return"]].copy()
    if purchases.empty:
        return pd.DataFrame(columns=FEATURE_COLUMNS + ["country"])

    # ---- order level ----
    orders = (
        purchases.groupby(["customer_id", "invoice"])
        .agg(
            order_date=("invoice_date", "min"),
            order_value=("line_total", "sum"),
            items=("quantity", "sum"),
        )
        .reset_index()
        .sort_values(["customer_id", "order_date"])
    )
    orders["gap"] = orders.groupby("customer_id")["order_date"].diff().dt.total_seconds() / 86400
    g = orders.groupby("customer_id")
    feats = pd.DataFrame(
        {
            "last_order": g["order_date"].max(),
            "first_order": g["order_date"].min(),
            "frequency": g["invoice"].nunique(),
            "monetary_total": g["order_value"].sum(),
            "monetary_avg": g["order_value"].mean(),
            "avg_basket_size": g["items"].mean(),
            "gap_mean": g["gap"].mean(),
            "gap_var": g["gap"].var(),
        }
    )
    feats["recency_days"] = (cutoff - feats["last_order"]).dt.total_seconds() / 86400
    feats["tenure_days"] = (cutoff - feats["first_order"]).dt.total_seconds() / 86400
    feats[["gap_mean", "gap_var"]] = feats[["gap_mean", "gap_var"]].fillna(0.0)
    feats["recency_ratio"] = feats["recency_days"] / (feats["gap_mean"] + 7.0)

    # ---- recent activity ----
    months_ago = np.floor((cutoff - orders["order_date"]).dt.total_seconds() / 86400 / 30).astype(
        int
    )
    orders["months_ago"] = months_ago
    recent90 = orders[(cutoff - orders["order_date"]).dt.days < 90]
    feats["orders_last_90d"] = recent90.groupby("customer_id")["invoice"].nunique()
    feats["spend_last_90d"] = recent90.groupby("customer_id")["order_value"].sum()

    # ---- frequency trend: OLS slope of monthly order counts over the last 12 months ----
    win = orders[orders["months_ago"] < 12]
    counts = win.groupby(["customer_id", "months_ago"]).size().unstack(fill_value=0)
    counts = counts.reindex(columns=range(12), fill_value=0).reindex(feats.index, fill_value=0)
    y = counts.to_numpy(dtype=float)[:, ::-1]  # oldest -> newest
    t = np.arange(12, dtype=float)
    tc = t - t.mean()
    feats["freq_trend"] = ((y - y.mean(axis=1, keepdims=True)) @ tc) / (tc @ tc)

    # ---- seasonal concentration: share of spend in the customer's peak calendar month ----
    orders["month"] = orders["order_date"].dt.month
    pos_val = orders.assign(order_value=orders["order_value"].clip(lower=0))
    monthly = pos_val.groupby(["customer_id", "month"])["order_value"].sum().unstack(fill_value=0.0)
    monthly = monthly.reindex(feats.index, fill_value=0.0)
    feats["seasonal_concentration"] = (
        monthly.max(axis=1) / monthly.sum(axis=1).replace(0, np.nan)
    ).fillna(0.0)

    # ---- returns ----
    feats["return_rate"] = hist.groupby("customer_id")["is_return"].mean()

    # ---- discount sensitivity (SKU median computed on pre-cutoff data only) ----
    sku_median = purchases.groupby("stock_code")["price"].transform("median")
    purchases["is_discounted"] = purchases["price"] < 0.9 * sku_median
    feats["discount_sensitivity"] = purchases.groupby("customer_id")["is_discounted"].mean()

    # ---- category affinity vector ----
    purchases["category"] = purchases["description"].map(assign_category)
    cat = (
        purchases.groupby(["customer_id", "category"])["line_total"]
        .sum()
        .clip(lower=0)
        .unstack(fill_value=0.0)
    )
    cat = cat.reindex(columns=CATEGORIES, fill_value=0.0).reindex(feats.index, fill_value=0.0)
    cat = cat.div(cat.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
    for c in CATEGORIES:
        feats[f"cat_share_{c}"] = cat[c]

    # ---- historical CLV (net of returns) ----
    feats["clv_historical"] = hist.groupby("customer_id")["line_total"].sum()

    # ---- country one-hot (low cardinality) ----
    country = hist.sort_values("invoice_date").groupby("customer_id")["country"].last()
    feats["country"] = country
    for c in TOP_COUNTRIES:
        feats[f"country_{c}"] = (country == c).astype(int)
    feats["country_Other"] = (~country.isin(TOP_COUNTRIES)).astype(int)

    # ---- engagement score: composite of percentile ranks (0-100) ----
    feats["engagement_score"] = (
        100
        * (
            _percentile_rank(-feats["recency_days"])
            + _percentile_rank(feats["frequency"])
            + _percentile_rank(feats["monetary_total"])
        )
        / 3
    )

    feats = feats.fillna(0.0)
    feats.index.name = "customer_id"
    return feats[FEATURE_COLUMNS + ["country"]]


def build_labels(
    tx: pd.DataFrame, customer_ids: pd.Index, cutoff: str | pd.Timestamp, horizon_days: int = 90
) -> pd.DataFrame:
    """Churn and 90-day value labels from the window ``[cutoff, cutoff + horizon)``."""
    cutoff = pd.Timestamp(cutoff)
    end = cutoff + pd.Timedelta(days=horizon_days)
    fut = tx[
        (tx["invoice_date"] >= cutoff) & (tx["invoice_date"] < end) & tx["customer_id"].notna()
    ]
    fut = fut.assign(customer_id=fut["customer_id"].astype(int))
    bought = fut[~fut["is_return"]].groupby("customer_id")["invoice"].nunique()
    spend = fut.groupby("customer_id")["line_total"].sum()
    labels = pd.DataFrame(index=customer_ids)
    labels["churn"] = (~labels.index.isin(bought.index)).astype(int)
    labels["clv_target"] = spend.reindex(labels.index).fillna(0.0).clip(lower=0.0)
    labels.index.name = "customer_id"
    return labels


def build_sequences(
    tx: pd.DataFrame, customer_ids: pd.Index, cutoff: str | pd.Timestamp, max_len: int = 12
) -> np.ndarray:
    """Left-padded order sequences, shape (n_customers, max_len, 4).

    Per order: log1p(order value), gap in days since previous order, days before cutoff,
    log1p(items). Only pre-cutoff orders are used.
    """
    cutoff = pd.Timestamp(cutoff)
    hist = point_in_time(tx, cutoff)
    purchases = hist[~hist["is_return"]]
    orders = (
        purchases.groupby(["customer_id", "invoice"])
        .agg(
            order_date=("invoice_date", "min"),
            value=("line_total", "sum"),
            items=("quantity", "sum"),
        )
        .reset_index()
        .sort_values(["customer_id", "order_date"])
    )
    orders["gap"] = (
        orders.groupby("customer_id")["order_date"].diff().dt.total_seconds().div(86400).fillna(0)
    )
    orders["since"] = (cutoff - orders["order_date"]).dt.total_seconds() / 86400
    orders["f_val"] = np.log1p(orders["value"].clip(lower=0))
    orders["f_items"] = np.log1p(orders["items"].clip(lower=0))
    orders["f_gap"] = orders["gap"] / 30.0
    orders["f_since"] = orders["since"] / 30.0
    cols = ["f_val", "f_gap", "f_since", "f_items"]
    index = {cid: i for i, cid in enumerate(customer_ids)}
    out = np.zeros((len(customer_ids), max_len, len(cols)), dtype=np.float32)
    for cid, grp in orders.groupby("customer_id"):
        if cid not in index:
            continue
        arr = grp[cols].to_numpy(dtype=np.float32)[-max_len:]
        out[index[cid], max_len - len(arr) :, :] = arr
    return out


def ensure_feature_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add one-hot country columns from a ``country`` string if absent; fill missing features."""
    out = df.copy()
    if "country" in out.columns:
        for c in TOP_COUNTRIES:
            if f"country_{c}" not in out.columns:
                out[f"country_{c}"] = (out["country"] == c).astype(int)
        if "country_Other" not in out.columns:
            out["country_Other"] = (~out["country"].isin(TOP_COUNTRIES)).astype(int)
    for col in COUNTRY_FEATURES:
        if col not in out.columns:
            out[col] = 0
    for col in FEATURE_COLUMNS:
        if col not in out.columns:
            out[col] = 0.0
    return out
