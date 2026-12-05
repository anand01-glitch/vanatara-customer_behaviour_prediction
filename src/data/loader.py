"""Raw data loading: xlsx workbook, ucimlrepo, or synthetic fallback."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.data.synthetic import generate_transactions
from src.utils.logging_utils import get_logger

RAW_COLUMNS = [
    "invoice",
    "stock_code",
    "description",
    "quantity",
    "invoice_date",
    "price",
    "customer_id",
    "country",
]
_RENAME = {
    "Invoice": "invoice",
    "InvoiceNo": "invoice",
    "StockCode": "stock_code",
    "Description": "description",
    "Quantity": "quantity",
    "InvoiceDate": "invoice_date",
    "Price": "price",
    "UnitPrice": "price",
    "Customer ID": "customer_id",
    "CustomerID": "customer_id",
    "Country": "country",
}


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename source columns to snake_case and coerce dtypes."""
    out = df.rename(columns=_RENAME)[RAW_COLUMNS].copy()
    out["invoice"] = out["invoice"].astype(str)
    out["stock_code"] = out["stock_code"].astype(str).str.strip().str.upper()
    out["invoice_date"] = pd.to_datetime(out["invoice_date"])
    out["quantity"] = pd.to_numeric(out["quantity"])
    out["price"] = pd.to_numeric(out["price"])
    out["customer_id"] = pd.to_numeric(out["customer_id"], errors="coerce")
    return out.sort_values("invoice_date").reset_index(drop=True)


def _from_xlsx(path: str) -> pd.DataFrame:
    sheets = [pd.read_excel(path, sheet_name=s) for s in ("Year 2009-2010", "Year 2010-2011")]
    return pd.concat(sheets, ignore_index=True)


def _from_uci(uci_id: int) -> pd.DataFrame:
    from ucimlrepo import fetch_ucirepo  # imported lazily: optional dependency

    ds = fetch_ucirepo(id=uci_id)
    # .data.original holds the full table (ids + features); .data.features alone lacks keys.
    return ds.data.original


def load_raw(cfg: dict) -> tuple[pd.DataFrame, str]:
    """Load transactions per ``data.source``; returns (frame, source_used)."""
    log = get_logger("data.loader", cfg["log_level"])
    source = cfg["data"]["source"]
    attempts = ["xlsx", "ucimlrepo", "synthetic"] if source == "auto" else [source]
    last_err: Exception | None = None
    for src in attempts:
        try:
            if src == "xlsx":
                if not Path(cfg["data"]["raw_xlsx"]).exists():
                    raise FileNotFoundError(cfg["data"]["raw_xlsx"])
                df = _from_xlsx(cfg["data"]["raw_xlsx"])
            elif src == "ucimlrepo":
                df = _from_uci(cfg["data"]["uci_id"])
            elif src == "synthetic":
                s = cfg["data"]["synthetic"]
                log.warning("Using SYNTHETIC data (real Online Retail II unavailable).")
                df = generate_transactions(s["n_customers"], s["start"], s["end"], cfg["seed"])
            else:
                raise ValueError(f"unknown data source {src}")
            log.info("Loaded %d rows from source '%s'", len(df), src)
            return standardize_columns(df), src
        except Exception as exc:  # noqa: BLE001 - fall through to next source
            last_err = exc
            log.info("Source '%s' unavailable (%s)", src, exc)
    raise RuntimeError(f"No data source could be loaded: {last_err}")
