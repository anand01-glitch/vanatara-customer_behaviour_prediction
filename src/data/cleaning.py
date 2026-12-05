"""Data cleaning rules (PRD sections 5.3 and 6.2). Pure functions, unit-testable."""

from __future__ import annotations

import pandas as pd

from src.utils.logging_utils import get_logger


def standardize_descriptions(df: pd.DataFrame) -> pd.DataFrame:
    """Map every StockCode to its most frequent cleaned description."""
    out = df.copy()
    out["description"] = (
        out["description"]
        .fillna("")
        .astype(str)
        .str.upper()
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
    )
    valid = out[out["description"] != ""]
    if len(valid):
        lookup = valid.groupby("stock_code")["description"].agg(lambda s: s.mode().iat[0])
        out["description"] = out["stock_code"].map(lookup).fillna(out["description"])
    return out


def iqr_bounds(series: pd.Series, k: float = 3.0) -> tuple[float, float]:
    """Tukey fences with multiplier ``k`` (3.0 = 'far out')."""
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    return float(q1 - k * iqr), float(q3 + k * iqr)


def clean_transactions(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, dict]:
    """Clean the standardized raw frame.

    Rules:
      * exact duplicate rows are removed (distinct repeated lines in one order differ in
        at least one field once timestamp/quantity vary, and are kept when identical rows are
        genuinely distinct purchases only if they carry different invoices);
      * administrative stock codes (postage, bank charges, ...) are removed;
      * non-positive prices (adjustments) are removed and counted;
      * returns/cancellations (invoice 'C...' or negative quantity) are KEPT and flagged;
      * data-entry errors (|quantity| or price beyond configured caps) are removed;
      * legitimate bulk orders beyond IQR fences are flagged, not removed.
    Rows with missing customer_id are kept (product-level analysis); customer-level code
    filters them out.
    """
    log = get_logger("data.cleaning", cfg["log_level"])
    d = cfg["data"]
    report: dict[str, int] = {"rows_in": len(df)}

    out = df.drop_duplicates().copy()
    report["duplicates_removed"] = len(df) - len(out)

    admin = set(d["admin_stock_codes"])
    mask_admin = out["stock_code"].isin(admin) | out["stock_code"].str.match(r"^[A-Z]+$", na=False)
    report["admin_rows_removed"] = int(mask_admin.sum())
    out = out[~mask_admin]

    mask_price = out["price"] <= 0
    report["non_positive_price_removed"] = int(mask_price.sum())
    out = out[~mask_price]

    mask_err = (out["quantity"].abs() > d["max_abs_quantity"]) | (out["price"] > d["max_price"])
    report["data_entry_errors_removed"] = int(mask_err.sum())
    out = out[~mask_err].copy()

    out["is_return"] = out["invoice"].str.startswith("C") | (out["quantity"] < 0)
    out["line_total"] = out["quantity"] * out["price"]

    lo_q, hi_q = iqr_bounds(out["quantity"].abs(), d["iqr_multiplier"])
    lo_p, hi_p = iqr_bounds(out["price"], d["iqr_multiplier"])
    out["is_outlier"] = (out["quantity"].abs() > hi_q) | (out["price"] > hi_p)
    report["bulk_outliers_flagged"] = int(out["is_outlier"].sum())

    out = standardize_descriptions(out)
    out = out.sort_values("invoice_date").reset_index(drop=True)
    report["rows_out"] = len(out)
    report["rows_missing_customer_id"] = int(out["customer_id"].isna().sum())
    log.info("Cleaning report: %s", report)
    return out, report
