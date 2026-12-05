"""Customer lifetime value (90-day forward value) regression."""

from __future__ import annotations

import time

import numpy as np
from sklearn.linear_model import Ridge
from xgboost import XGBRegressor

from src.utils.logging_utils import get_logger
from src.utils.metrics import regression_metrics


def train_clv_models(data: dict, cfg: dict) -> dict:
    """Train Ridge baseline and XGBoost regressor on log1p(target); pick best on validation RMSE."""
    log = get_logger("models.clv", cfg["log_level"])
    seed = cfg["seed"]
    cap = float(np.percentile(data["c_train"], 99.5))
    ytr = np.log1p(data["c_train"])
    yva = data["c_val"]
    results = {}

    t = time.time()
    ridge = Ridge(alpha=10.0, random_state=seed).fit(data["Xs_train"], ytr)
    results["ridge"] = {"estimator": ridge, "scaled": True, "secs": time.time() - t}

    t = time.time()
    xgb = XGBRegressor(
        n_estimators=600,
        learning_rate=0.03,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=3,
        reg_lambda=5.0,
        early_stopping_rounds=30,
        random_state=seed,
        n_jobs=1,
        verbosity=0,
        tree_method="hist",
    )
    xgb.fit(data["X_train"], ytr, eval_set=[(data["X_val"], np.log1p(yva))], verbose=False)
    results["xgboost_regressor"] = {"estimator": xgb, "scaled": False, "secs": time.time() - t}

    t = time.time()
    xgb_raw = XGBRegressor(
        n_estimators=600,
        learning_rate=0.03,
        max_depth=3,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,
        reg_lambda=10.0,
        early_stopping_rounds=30,
        random_state=seed,
        n_jobs=1,
        verbosity=0,
        tree_method="hist",
    )
    xgb_raw.fit(data["X_train"], data["c_train"], eval_set=[(data["X_val"], yva)], verbose=False)
    results["xgboost_raw_target"] = {
        "estimator": xgb_raw,
        "scaled": False,
        "raw": True,
        "secs": time.time() - t,
    }

    for name, r in results.items():
        pred = predict_clv(
            r["estimator"],
            data["Xs_val"] if r["scaled"] else data["X_val"],
            raw=r.get("raw", False),
            cap=cap,
        )
        r["val_metrics"] = regression_metrics(yva, pred)
        log.info(
            "CLV %-18s val R2 %.3f RMSE %.1f",
            name,
            r["val_metrics"]["r2"],
            r["val_metrics"]["rmse"],
        )
    best = min(results, key=lambda k: results[k]["val_metrics"]["rmse"])
    return {"models": results, "best": best, "cap": cap}


def predict_clv(est, X, raw: bool = False, cap: float | None = None) -> np.ndarray:
    """Predict value on the original scale.

    Log-target models are back-transformed with expm1; ``raw`` models predict currency directly.
    Predictions are floored at zero and capped at ``cap`` (the 99.5th percentile of the training
    target) so a single extreme feature vector cannot produce an absurd extrapolation.
    """
    pred = est.predict(X)
    return np.clip(pred if raw else np.expm1(pred), 0.0, cap)
