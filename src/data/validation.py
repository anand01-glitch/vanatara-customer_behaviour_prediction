"""Automated data validation: fails loudly when expectations are violated."""

from __future__ import annotations

import pandas as pd

from src.data.loader import RAW_COLUMNS


class DataValidationError(ValueError):
    """Raised when a validation rule fails."""


def validate_raw(df: pd.DataFrame, cfg: dict) -> None:
    """Schema, null-rate and date-range checks for the standardized raw frame."""
    v = cfg["data"]["validation"]
    missing = [c for c in RAW_COLUMNS if c not in df.columns]
    if missing:
        raise DataValidationError(f"Missing required columns: {missing}")
    if df.empty:
        raise DataValidationError("Dataset is empty")
    for col, max_rate in v["max_null_rate"].items():
        rate = df[col].isna().mean()
        if rate > max_rate:
            raise DataValidationError(f"Null rate for '{col}' is {rate:.3%} > {max_rate:.3%}")
    cust_rate = df["customer_id"].isna().mean()
    if cust_rate > v["max_missing_customer_id_rate"]:
        raise DataValidationError(f"Missing customer_id rate {cust_rate:.2%} too high")
    lo, hi = pd.Timestamp(v["min_date"]), pd.Timestamp(v["max_date"])
    if df["invoice_date"].min() < lo or df["invoice_date"].max() > hi:
        raise DataValidationError(
            f"Invoice dates outside [{lo.date()}, {hi.date()}]: "
            f"{df['invoice_date'].min()} .. {df['invoice_date'].max()}"
        )


def validate_clean(df: pd.DataFrame) -> None:
    """Post-cleaning invariants required before feature engineering."""
    if (df["price"] <= 0).any():
        raise DataValidationError("Non-positive prices remain after cleaning")
    if df.duplicated().any():
        raise DataValidationError("Exact duplicate rows remain after cleaning")
    for col in ("line_total", "is_return", "is_outlier"):
        if col not in df.columns:
            raise DataValidationError(f"Cleaned frame missing '{col}'")
