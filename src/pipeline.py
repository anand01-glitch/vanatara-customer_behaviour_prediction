"""End-to-end pipeline: raw data -> features -> models -> segments -> explanations -> database.

Usage::

    python -m src.pipeline                 # all stages
    python -m src.pipeline --stages data features
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src import db
from src.data.cleaning import clean_transactions
from src.data.loader import load_raw
from src.data.validation import validate_clean, validate_raw
from src.explainability.explain import global_explanations
from src.features.builder import build_customer_features, build_labels, build_sequences
from src.features.constants import FEATURE_COLUMNS
from src.models.train import run_training
from src.scoring import Scorer
from src.segmentation.cluster import run_segmentation
from src.utils.config import load_config
from src.utils.logging_utils import get_logger

STAGES = ["data", "features", "train", "segment", "explain", "score", "report"]


def _p(cfg: dict, key: str, name: str) -> Path:
    path = Path(cfg["paths"][key])
    path.mkdir(parents=True, exist_ok=True)
    return path / name


def stage_data(cfg: dict) -> None:
    """Load, validate and clean the raw transactions."""
    log = get_logger("pipeline", cfg["log_level"])
    raw, source = load_raw(cfg)
    validate_raw(raw, cfg)
    clean, report = clean_transactions(raw, cfg)
    validate_clean(clean)
    clean.to_csv(_p(cfg, "interim_dir", "transactions_clean.csv"), index=False)
    info = {
        "data_source": source,
        "cleaning_report": report,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    _p(cfg, "interim_dir", "run_info.json").write_text(json.dumps(info, indent=2))
    log.info("Stage data done: %d clean rows (source=%s)", len(clean), source)


def _read_clean(cfg: dict) -> pd.DataFrame:
    return pd.read_csv(
        _p(cfg, "interim_dir", "transactions_clean.csv"),
        parse_dates=["invoice_date"],
        dtype={"invoice": str, "stock_code": str},
    )


def stage_features(cfg: dict) -> None:
    """Build the point-in-time customer feature table, labels and order sequences."""
    log = get_logger("pipeline", cfg["log_level"])
    tx = _read_clean(cfg)
    f = cfg["features"]
    feats = build_customer_features(tx, f["cutoff_date"])
    labels = build_labels(tx, feats.index, f["cutoff_date"], f["churn_horizon_days"])
    seq = build_sequences(tx, feats.index, f["cutoff_date"], f["sequence_length"])
    table = feats.join(labels)
    table.to_csv(_p(cfg, "processed_dir", "customer_features.csv"))
    np.save(_p(cfg, "processed_dir", "sequences.npy"), seq)
    log.info(
        "Stage features done: %d customers, churn rate %.1f%%",
        len(table),
        100 * labels.churn.mean(),
    )


def _read_table(cfg: dict) -> pd.DataFrame:
    return pd.read_csv(_p(cfg, "processed_dir", "customer_features.csv"), index_col="customer_id")


def stage_train(cfg: dict) -> None:
    """Train and evaluate all models; persist artifacts."""
    table = _read_table(cfg)
    seq = np.load(_p(cfg, "processed_dir", "sequences.npy"))
    run_training(cfg, table, seq)


def stage_segment(cfg: dict) -> None:
    """Fit segmentation models and persist profiles."""
    log = get_logger("pipeline", cfg["log_level"])
    table = _read_table(cfg)
    res = run_segmentation(table, cfg)
    art = Path(cfg["paths"]["artifacts_dir"])
    joblib.dump(
        {"kmeans": res["kmeans"], "scaler": res["scaler"], "names": res["names"]},
        art / "segmentation.joblib",
    )
    res["profile"].to_csv(art / "segment_profiles.csv")
    res["comparison"].to_csv(art / "segmentation_comparison.csv", index=False)
    res["k_sweep"].to_csv(art / "kmeans_k_sweep.csv", index=False)
    log.info(
        "Stage segment done: k=%d\n%s",
        res["best_k"],
        res["profile"][["segment_label", "customers"]],
    )


def stage_explain(cfg: dict) -> None:
    """Global SHAP, individual SHAP, LIME comparison and PDP figures."""
    art = Path(cfg["paths"]["artifacts_dir"])
    table = _read_table(cfg)
    split = pd.read_csv(_p(cfg, "processed_dir", "splits.csv"), index_col="customer_id")["split"]
    model = joblib.load(art / "churn_model.joblib")
    X = table[FEATURE_COLUMNS]
    test = X[split.reindex(X.index) == "test"]
    sample = test.sample(min(500, len(test)), random_state=cfg["seed"])
    background = pd.read_csv(art / "lime_background.csv")
    proba = model.predict_proba(test)[:, 1]
    res = global_explanations(
        model, sample, test, proba, background, str(Path(cfg["paths"]["docs_dir"]) / "figures")
    )
    (art / "explainability.json").write_text(json.dumps(res, indent=2, default=str))


def stage_score(cfg: dict) -> None:
    """Batch-score every customer and persist customers/transactions/predictions/segments."""
    log = get_logger("pipeline", cfg["log_level"])
    table = _read_table(cfg)
    scorer = Scorer(cfg["paths"]["artifacts_dir"])
    scored = scorer.score(table)
    engine = db.get_engine(cfg["paths"]["database_url"])
    db.reset_schema(engine)

    tier = pd.qcut(table["monetary_total"].rank(method="first"), 3, labels=["low", "mid", "high"])
    cust = table[
        [
            "country",
            "recency_days",
            "frequency",
            "monetary_total",
            "monetary_avg",
            "clv_historical",
            "engagement_score",
        ]
    ].copy()
    cust["value_tier"] = tier.astype(str)
    cust["features_json"] = table[FEATURE_COLUMNS].apply(lambda r: json.dumps(r.to_dict()), axis=1)
    cust = cust.reset_index()
    db.write_table(engine, "customers", cust)

    tx = _read_clean(cfg)
    tx = tx[tx["customer_id"].isin(table.index)].copy()
    tx["customer_id"] = tx["customer_id"].astype(int)
    tx["is_return"] = tx["is_return"].astype(int)
    db.write_table(engine, "transactions", tx)

    pred = scored[
        [
            "churn_probability",
            "churn_flag",
            "clv_pred",
            "anomaly_score",
            "is_anomaly",
            "risk_score",
            "scored_at",
        ]
    ].reset_index()
    db.write_table(engine, "predictions", pred)
    seg = scored[["segment_id", "segment_label"]].reset_index()
    db.write_table(engine, "segments", seg)
    log.info(
        "Stage score done: %d customers persisted (churn flagged: %d, anomalies: %d)",
        len(scored),
        scored["churn_flag"].sum(),
        scored["is_anomaly"].sum(),
    )


def stage_report(cfg: dict) -> None:
    """Architecture/ER/workflow diagrams and the final report."""
    from src.reporting import build_report, draw_diagrams

    draw_diagrams(cfg)
    build_report(cfg)


def run_pipeline(cfg: dict, stages: list[str] | None = None) -> None:
    """Run the requested stages in order."""
    log = get_logger("pipeline", cfg["log_level"])
    funcs = {
        "data": stage_data,
        "features": stage_features,
        "train": stage_train,
        "segment": stage_segment,
        "explain": stage_explain,
        "score": stage_score,
        "report": stage_report,
    }
    for st in stages or STAGES:
        log.info("=== stage: %s ===", st)
        funcs[st](cfg)


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--stages", nargs="+", choices=STAGES, default=STAGES)
    args = ap.parse_args()
    run_pipeline(load_config(args.config), args.stages)


if __name__ == "__main__":
    main()
