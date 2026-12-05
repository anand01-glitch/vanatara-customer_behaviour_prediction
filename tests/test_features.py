"""Unit tests: cleaning, validation, feature engineering and leakage prevention."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.cleaning import clean_transactions
from src.data.validation import DataValidationError, validate_raw
from src.features.builder import (
    build_customer_features,
    build_labels,
    build_sequences,
    point_in_time,
)
from src.features.constants import FEATURE_COLUMNS
from src.models.splits import stratified_split
from src.utils.config import load_config
from src.utils.metrics import classification_metrics, pick_threshold

CUTOFF = pd.Timestamp("2011-09-09")


def _tx(rows):
    df = pd.DataFrame(
        rows,
        columns=[
            "invoice",
            "stock_code",
            "description",
            "quantity",
            "invoice_date",
            "price",
            "customer_id",
            "country",
        ],
    )
    df["invoice_date"] = pd.to_datetime(df["invoice_date"])
    df["is_return"] = df["invoice"].str.startswith("C") | (df["quantity"] < 0)
    df["line_total"] = df["quantity"] * df["price"]
    df["is_outlier"] = False
    return df


@pytest.fixture()
def tx():
    return _tx(
        [
            ("1", "10001A", "BAG A", 2, "2011-06-01", 5.0, 1, "United Kingdom"),
            ("2", "10002A", "MUG B", 1, "2011-07-01", 4.0, 1, "United Kingdom"),
            ("C3", "10002A", "MUG B", -1, "2011-07-05", 4.0, 1, "United Kingdom"),
            ("4", "10001A", "BAG A", 3, "2011-08-20", 5.0, 2, "Germany"),
            # after cutoff -> labels only
            ("5", "10001A", "BAG A", 1, "2011-09-20", 5.0, 1, "United Kingdom"),
        ]
    )


def test_feature_values(tx):
    f = build_customer_features(tx, CUTOFF)
    assert set(FEATURE_COLUMNS).issubset(f.columns)
    c1 = f.loc[1]
    assert c1["frequency"] == 2
    assert c1["monetary_total"] == pytest.approx(14.0)  # 10 + 4 gross purchases
    assert c1["clv_historical"] == pytest.approx(10.0)  # net of the 4.0 return
    assert c1["recency_days"] == pytest.approx((CUTOFF - pd.Timestamp("2011-07-01")).days)
    assert c1["gap_mean"] == pytest.approx(30.0)
    assert c1["return_rate"] == pytest.approx(1 / 3)
    assert f.loc[2, "country_Germany"] == 1


def test_no_leakage_post_cutoff_rows_do_not_change_features(tx):
    """Adding any amount of future data must not change a single feature value."""
    base = build_customer_features(tx[tx["invoice_date"] < CUTOFF], CUTOFF)
    extra = _tx(
        [
            ("9", "10001A", "BAG A", 50, "2011-10-01", 5.0, 1, "United Kingdom"),
            ("10", "10003A", "NEW", 5, "2011-11-01", 9.0, 3, "France"),
        ]
    )
    with_future = build_customer_features(pd.concat([tx, extra], ignore_index=True), CUTOFF)
    pd.testing.assert_frame_equal(base, with_future.loc[base.index])
    assert 3 not in with_future.index  # customers first seen after cutoff are not scored


def test_point_in_time_filter_is_strict(tx):
    sub = point_in_time(tx, pd.Timestamp("2011-07-01"))
    assert sub["invoice_date"].max() < pd.Timestamp("2011-07-01")


def test_labels_use_only_future_window(tx):
    f = build_customer_features(tx, CUTOFF)
    lab = build_labels(tx, f.index, CUTOFF, 90)
    assert lab.loc[1, "churn"] == 0 and lab.loc[2, "churn"] == 1
    assert lab.loc[1, "clv_target"] == pytest.approx(5.0)


def test_sequences_are_left_padded_and_leak_free(tx):
    f = build_customer_features(tx, CUTOFF)
    seq = build_sequences(tx, f.index, CUTOFF, max_len=4)
    assert seq.shape == (2, 4, 4)
    assert (seq[0, :2] == 0).all() and (seq[0, 2:] != 0).any()
    seq_future = build_sequences(
        _tx([("9", "10001A", "BAG A", 50, "2011-10-01", 5.0, 1, "X")]).pipe(
            lambda e: pd.concat([tx, e], ignore_index=True)
        ),
        f.index,
        CUTOFF,
        max_len=4,
    )
    np.testing.assert_array_equal(seq, seq_future)


def test_cleaning_rules():
    cfg = load_config(overrides={"log_level": "ERROR"})
    raw = pd.DataFrame(
        {
            "invoice": ["1", "1", "2", "3", "C4", "5", "6"],
            "stock_code": ["10001A", "10001A", "10002A", "POST", "10001A", "10003A", "10004A"],
            "description": ["bag  a", "bag  a", "mug", "POSTAGE", "bag a", "x", "y"],
            "quantity": [1, 1, 2, 1, -1, 1, 20000],
            "invoice_date": pd.to_datetime(["2011-01-01"] * 7),
            "price": [5.0, 5.0, 0.0, 18.0, 5.0, 3.0, 1.0],
            "customer_id": [1, 1, 1, 1, 1, np.nan, 1],
            "country": ["UK"] * 7,
        }
    )
    clean, rep = clean_transactions(raw, cfg)
    assert rep["duplicates_removed"] == 1
    assert rep["admin_rows_removed"] == 1
    assert rep["non_positive_price_removed"] == 1
    assert rep["data_entry_errors_removed"] == 1
    assert clean["is_return"].sum() == 1  # return kept and flagged
    assert clean["customer_id"].isna().sum() == 1  # missing id kept for product-level use
    assert (clean["price"] > 0).all()


def test_validation_fails_loudly():
    cfg = load_config()
    df = pd.DataFrame(
        {
            "invoice": ["1"],
            "stock_code": ["1"],
            "description": ["x"],
            "quantity": [1],
            "invoice_date": pd.to_datetime(["2001-01-01"]),
            "price": [1.0],
            "customer_id": [1.0],
            "country": ["UK"],
        }
    )
    with pytest.raises(DataValidationError):
        validate_raw(df, cfg)
    with pytest.raises(DataValidationError):
        validate_raw(df.drop(columns=["price"]), cfg)


def test_stratified_split_proportions_and_disjoint():
    y = np.array([0] * 700 + [1] * 300)
    a, b, c = stratified_split(y, 0.7, 0.15, 0.15, 1)
    assert len(set(a) & set(b)) == len(set(a) & set(c)) == len(set(b) & set(c)) == 0
    assert len(a) + len(b) + len(c) == 1000
    for idx in (a, b, c):
        assert y[idx].mean() == pytest.approx(0.3, abs=0.02)


def test_metrics_and_threshold():
    y = np.array([0, 0, 0, 1, 1, 1])
    p = np.array([0.1, 0.2, 0.6, 0.4, 0.7, 0.9])
    m = classification_metrics(y, p, 0.5)
    assert m["tp"] == 2 and m["fp"] == 1 and m["fn"] == 1 and m["tn"] == 2
    assert m["recall"] == pytest.approx(2 / 3)
    thr = pick_threshold(y, p, min_recall=0.99)
    assert classification_metrics(y, p, thr)["recall"] >= 0.99
