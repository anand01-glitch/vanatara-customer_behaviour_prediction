"""Prediction endpoints: single, batch (CSV upload) and stored lookup."""

from __future__ import annotations

import io
import json

import pandas as pd
from fastapi import APIRouter, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import Response

from api.schemas.models import BatchResponse, CustomerFeatures, Prediction
from src import db
from src.features.builder import ensure_feature_columns
from src.features.constants import FEATURE_COLUMNS

router = APIRouter(prefix="/predict", tags=["prediction"])
REQUIRED = ["recency_days", "frequency", "monetary_total"]


def complete_features(df: pd.DataFrame) -> pd.DataFrame:
    """Fill derivable fields (average order value, ratio, tenure, ...) from the supplied ones."""
    out = df.copy()
    freq = out["frequency"].clip(lower=1)
    if "monetary_avg" not in out or out["monetary_avg"].isna().any():
        out["monetary_avg"] = out.get(
            "monetary_avg", pd.Series(index=out.index, dtype=float)
        ).fillna(out["monetary_total"] / freq)
    if "clv_historical" not in out or out["clv_historical"].isna().any():
        out["clv_historical"] = out.get(
            "clv_historical", pd.Series(index=out.index, dtype=float)
        ).fillna(out["monetary_total"])
    if "tenure_days" not in out or out["tenure_days"].isna().any():
        base = out["recency_days"] + out.get("gap_mean", 0.0) * (freq - 1)
        out["tenure_days"] = out.get("tenure_days", pd.Series(index=out.index, dtype=float)).fillna(
            base
        )
    gap = out["gap_mean"] if "gap_mean" in out else 0.0
    out["recency_ratio"] = out["recency_days"] / (gap + 7.0)
    return ensure_feature_columns(out)


def _to_predictions(scored: pd.DataFrame, ids) -> list[Prediction]:
    items = []
    for cid, (_, r) in zip(ids, scored.iterrows(), strict=True):
        items.append(
            Prediction(
                customer_id=None if pd.isna(cid) else int(cid),
                churn_probability=float(r["churn_probability"]),
                churn_flag=bool(r["churn_flag"]),
                clv_pred=float(r["clv_pred"]),
                anomaly_score=float(r["anomaly_score"]),
                is_anomaly=bool(r["is_anomaly"]),
                risk_score=float(r["risk_score"]),
                segment_id=int(r["segment_id"]) if "segment_id" in r else None,
                segment_label=str(r["segment_label"]) if "segment_label" in r else None,
            )
        )
    return items


@router.post("", response_model=Prediction, summary="Score a single customer")
def predict_single(payload: CustomerFeatures, request: Request) -> Prediction:
    """Return churn probability, predicted CLV, anomaly flag and segment for one customer."""
    df = pd.DataFrame([payload.model_dump(exclude={"customer_id"})])
    scored = request.app.state.scorer.score(complete_features(df))
    return _to_predictions(scored, [payload.customer_id])[0]


@router.post("/batch", response_model=BatchResponse, summary="Score a CSV of customers")
async def predict_batch(
    request: Request,
    file: UploadFile = File(...),
    format: str = Query("json", pattern="^(json|csv)$"),
):
    """Upload a CSV with at least ``recency_days, frequency, monetary_total`` columns."""
    cfg = request.app.state.cfg
    raw = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(raw))
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(400, f"Could not parse CSV: {exc}") from exc
    if len(df) == 0:
        raise HTTPException(400, "CSV contains no rows")
    if len(df) > cfg["api"]["max_batch_rows"]:
        raise HTTPException(413, f"Too many rows ({len(df)} > {cfg['api']['max_batch_rows']})")
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise HTTPException(422, f"Missing required column(s): {missing}")
    for col in df.columns.intersection(FEATURE_COLUMNS):
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise HTTPException(422, f"Column '{col}' must be numeric")
    if df[REQUIRED].isna().any().any() or (df[REQUIRED] < 0).any().any():
        raise HTTPException(422, "Required columns must be non-negative and non-null")
    ids = df["customer_id"] if "customer_id" in df.columns else pd.Series([None] * len(df))
    scored = request.app.state.scorer.score(
        complete_features(df.drop(columns=["customer_id"], errors="ignore"))
    )
    if format == "csv":
        out = scored.copy()
        out.insert(0, "customer_id", ids.to_numpy())
        return Response(out.to_csv(index=False), media_type="text/csv")
    preds = _to_predictions(scored, ids)
    return BatchResponse(
        n_rows=len(preds), n_flagged=sum(p.churn_flag for p in preds), predictions=preds
    )


@router.get("/{customer_id}", response_model=Prediction, summary="Stored prediction for a customer")
def stored_prediction(customer_id: int, request: Request) -> Prediction:
    """Look up the persisted batch-scored prediction (PostgreSQL)."""
    eng = request.app.state.engine
    df = db.read_sql(
        eng,
        "SELECT p.*, s.segment_id, s.segment_label FROM predictions p "
        "LEFT JOIN segments s ON s.customer_id = p.customer_id "
        "WHERE p.customer_id = :cid",
        cid=customer_id,
    )
    if df.empty:
        raise HTTPException(404, f"Customer {customer_id} not found")
    r = df.iloc[0]
    return Prediction(
        customer_id=customer_id,
        churn_probability=float(r["churn_probability"]),
        churn_flag=bool(r["churn_flag"]),
        clv_pred=float(r["clv_pred"]),
        anomaly_score=float(r["anomaly_score"]),
        is_anomaly=bool(r["is_anomaly"]),
        risk_score=float(r["risk_score"]),
        segment_id=None if pd.isna(r["segment_id"]) else int(r["segment_id"]),
        segment_label=r["segment_label"],
    )


def load_customer_features(engine, customer_id: int) -> pd.DataFrame:
    """Feature row for a stored customer (one-row DataFrame)."""
    df = db.read_sql(
        engine, "SELECT features_json FROM customers WHERE customer_id = :cid", cid=customer_id
    )
    if df.empty:
        raise HTTPException(404, f"Customer {customer_id} not found")
    return pd.DataFrame([json.loads(df.iloc[0]["features_json"])])
