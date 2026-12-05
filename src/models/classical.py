"""Classical ML churn models with cross-validated tuning (train set only)."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.utils.logging_utils import get_logger

SCALED_MODELS = {"logistic_regression", "knn"}


@dataclass
class FittedModel:
    """A trained model plus the bookkeeping needed for logging/comparison."""

    name: str
    estimator: object
    params: dict
    cv_auc_mean: float
    cv_auc_std: float
    train_seconds: float
    scaled: bool
    extra: dict = field(default_factory=dict)


def _cv_auc(est, X, y, folds, seed):
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    scores = cross_val_score(est, X, y, cv=skf, scoring="roc_auc", n_jobs=-1)
    return float(scores.mean()), float(scores.std())


def _search(est, grid, X, y, cfg):
    skf = StratifiedKFold(n_splits=cfg["cv_folds"], shuffle=True, random_state=cfg["seed"])
    rs = RandomizedSearchCV(
        est,
        grid,
        n_iter=cfg["models"]["search_iterations"],
        scoring="roc_auc",
        cv=skf,
        random_state=cfg["seed"],
        n_jobs=-1,
        refit=True,
    )
    rs.fit(X, y)
    idx = rs.best_index_
    return (
        rs.best_estimator_,
        rs.best_params_,
        float(rs.cv_results_["mean_test_score"][idx]),
        float(rs.cv_results_["std_test_score"][idx]),
    )


def train_classical_models(data: dict, cfg: dict) -> dict[str, FittedModel]:
    """Train the six required classical models.

    ``data`` holds X_train/X_val (raw) and Xs_train/Xs_val (scaled) plus y_train/y_val.
    Hyper-parameter search uses 5-fold stratified CV on the training set only; the validation
    set is used for XGBoost early stopping; the test set is never seen here.
    """
    log = get_logger("models.classical", cfg["log_level"])
    seed, folds, mcfg = cfg["seed"], cfg["cv_folds"], cfg["models"]
    X, Xs, y = data["X_train"], data["Xs_train"], data["y_train"]
    pos_weight = float((y == 0).sum() / max((y == 1).sum(), 1))
    out: dict[str, FittedModel] = {}

    def record(name, est, params, cv, secs, scaled, **extra):
        out[name] = FittedModel(name, est, params, cv[0], cv[1], secs, scaled, extra)
        log.info("%-20s CV AUC %.4f ± %.4f (%.1fs)", name, cv[0], cv[1], secs)

    # 1. Logistic regression (L2 penalty; coefficients double as explainability)
    t = time.time()
    lr = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, random_state=seed)
    cv = _cv_auc(lr, Xs, y, folds, seed)
    lr.fit(Xs, y)
    record("logistic_regression", lr, {"C": 1.0, "penalty": "l2"}, cv, time.time() - t, True)

    # 2. Decision tree (sanity-check baseline)
    t = time.time()
    dt = DecisionTreeClassifier(
        max_depth=5, min_samples_leaf=20, class_weight="balanced", random_state=seed
    )
    cv = _cv_auc(dt, X, y, folds, seed)
    dt.fit(X, y)
    record(
        "decision_tree", dt, {"max_depth": 5, "min_samples_leaf": 20}, cv, time.time() - t, False
    )

    # 3. Random forest
    t = time.time()
    rf, p, m, s = _search(
        RandomForestClassifier(class_weight="balanced_subsample", random_state=seed, n_jobs=1),
        mcfg["random_forest"],
        X,
        y,
        cfg,
    )
    record("random_forest", rf, p, (m, s), time.time() - t, False)

    # 4. XGBoost: tune, then refit with early stopping on the validation fold
    t = time.time()
    base = XGBClassifier(
        n_estimators=300,
        scale_pos_weight=pos_weight,
        eval_metric="auc",
        random_state=seed,
        n_jobs=1,
        tree_method="hist",
        verbosity=0,
    )
    _, p, m, s = _search(base, mcfg["xgboost"], X, y, cfg)
    xgb = XGBClassifier(
        **{**base.get_params(), **p, "n_estimators": 600, "early_stopping_rounds": 30}
    )
    xgb.fit(X, y, eval_set=[(data["X_val"], data["y_val"])], verbose=False)
    record(
        "xgboost",
        xgb,
        {**p, "best_iteration": int(xgb.best_iteration)},
        (m, s),
        time.time() - t,
        False,
    )

    # 5. LightGBM
    t = time.time()
    lgb_base = LGBMClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=seed,
        n_jobs=1,
        verbose=-1,
        subsample_freq=1,
    )
    lgb, p, m, s = _search(lgb_base, mcfg["lightgbm"], X, y, cfg)
    record("lightgbm", lgb, p, (m, s), time.time() - t, False)

    # 6. KNN (distance-based comparison; needs scaled features)
    t = time.time()
    knn, p, m, s = _search(
        KNeighborsClassifier(weights="distance"),
        mcfg["knn"],
        Xs,
        y,
        {**cfg, "models": {**mcfg, "search_iterations": len(mcfg["knn"]["n_neighbors"])}},
    )
    record("knn", knn, p, (m, s), time.time() - t, True)

    return out


def predict_proba(fm: FittedModel, X: np.ndarray, Xs: np.ndarray) -> np.ndarray:
    """Positive-class probability, using scaled inputs for scale-sensitive models."""
    return fm.estimator.predict_proba(Xs if fm.scaled else X)[:, 1]
