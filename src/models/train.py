"""Training orchestration: classical + deep churn models, CLV regression, anomaly detection.

Discipline (PRD 8.3): fixed seed, stratified 70/15/15 split, CV tuning on train only, the test
set is evaluated exactly once at the end, and every run is logged to ``experiment_log.csv``.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from src.features.constants import FEATURE_COLUMNS, SPEND_FEATURES  # noqa: E402
from src.models import deep  # noqa: E402
from src.models.classical import predict_proba, train_classical_models  # noqa: E402
from src.models.clv import predict_clv, train_clv_models  # noqa: E402
from src.models.splits import stratified_split  # noqa: E402
from src.utils.logging_utils import get_logger  # noqa: E402
from src.utils.metrics import (
    classification_metrics,
    pick_threshold,
    regression_metrics,
)  # noqa: E402
from src.utils.runlog import log_run, read_log, reset_log  # noqa: E402


def ae_transform(df: pd.DataFrame) -> np.ndarray:
    """log1p-transform the spending-pattern features used by the autoencoder."""
    return np.log1p(df[SPEND_FEATURES].clip(lower=0)).to_numpy()


def _plot_history(hist: dict, title: str, path: Path) -> None:
    plt.figure(figsize=(5, 3.2))
    plt.plot(hist["train"], label="train")
    plt.plot(hist["val"], label="validation")
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=130)
    plt.close("all")


def run_training(cfg: dict, table: pd.DataFrame, sequences: np.ndarray) -> dict:
    """Train everything, persist artifacts and return a summary dict."""
    log = get_logger("models.train", cfg["log_level"])
    seed = cfg["seed"]
    art = Path(cfg["paths"]["artifacts_dir"])
    (art / "classical").mkdir(parents=True, exist_ok=True)
    fig_dir = Path(cfg["paths"]["docs_dir"]) / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    reset_log(str(art))
    deep.set_seed(seed)

    X_df = table[FEATURE_COLUMNS]
    y = table["churn"].to_numpy()
    s = cfg["split"]
    i_tr, i_va, i_te = stratified_split(y, s["train"], s["val"], s["test"], seed)
    split_col = np.empty(len(table), dtype=object)
    split_col[i_tr], split_col[i_va], split_col[i_te] = "train", "val", "test"
    pd.Series(split_col, index=table.index, name="split").to_csv(
        Path(cfg["paths"]["processed_dir"]) / "splits.csv"
    )

    scaler = StandardScaler().fit(X_df.iloc[i_tr])
    X = X_df.to_numpy()
    Xs = scaler.transform(X_df)
    clv = table["clv_target"].to_numpy()
    data = {
        "X_train": X[i_tr],
        "X_val": X[i_va],
        "Xs_train": Xs[i_tr],
        "Xs_val": Xs[i_va],
        "y_train": y[i_tr],
        "y_val": y[i_va],
        "c_train": clv[i_tr],
        "c_val": clv[i_va],
    }
    log.info(
        "Split sizes train/val/test = %d/%d/%d, churn rate %.1f%%",
        len(i_tr),
        len(i_va),
        len(i_te),
        100 * y.mean(),
    )

    # ------------------------------------------------------------------ classical
    classical = train_classical_models(data, cfg)

    # ------------------------------------------------------------------ deep: ANN
    dcfg = cfg["models"]["deep"]
    ann = deep.ANN(Xs.shape[1], dcfg["ann_hidden"], dcfg["dropout"])
    ann_fit = deep.fit_classifier(
        ann, data["Xs_train"], data["y_train"], data["Xs_val"], data["y_val"], dcfg, seed
    )
    _plot_history(ann_fit["history"], "ANN loss", fig_dir / "loss_ann.png")

    # ------------------------------------------------------------------ deep: LSTM
    lstm = deep.LSTMClassifier(sequences.shape[2], dcfg["lstm_hidden"], dcfg["dropout"])
    seq_mu = sequences[i_tr].reshape(-1, sequences.shape[2]).mean(0)
    seq_sd = sequences[i_tr].reshape(-1, sequences.shape[2]).std(0) + 1e-6
    seq_n = (sequences - seq_mu) / seq_sd
    lstm_fit = deep.fit_classifier(lstm, seq_n[i_tr], y[i_tr], seq_n[i_va], y[i_va], dcfg, seed)
    _plot_history(lstm_fit["history"], "LSTM loss", fig_dir / "loss_lstm.png")

    # ------------------------------------------------------------------ autoencoder
    ae_scaler = StandardScaler().fit(ae_transform(X_df.iloc[i_tr]))
    A = ae_scaler.transform(ae_transform(X_df))
    ae_fit = deep.fit_autoencoder(A[i_tr], A[i_va], dcfg, seed)
    _plot_history(ae_fit["history"], "Autoencoder loss", fig_dir / "loss_autoencoder.png")
    ae_err_all = deep.reconstruction_error(ae_fit["model"], A)
    log_run(
        str(art),
        "autoencoder",
        "val",
        "anomaly",
        {
            "threshold": ae_fit["threshold"],
            "flagged_pct_all": float((ae_err_all > ae_fit["threshold"]).mean() * 100),
        },
    )

    # ------------------------------------------------------------------ probabilities
    probas: dict[str, dict[str, np.ndarray]] = {"val": {}, "test": {}}
    for name, fm in classical.items():
        for part, idx in (("val", i_va), ("test", i_te)):
            probas[part][name] = predict_proba(fm, X[idx], Xs[idx])
    probas["val"]["ann"] = deep.predict_proba_torch(ann, Xs[i_va])
    probas["test"]["ann"] = deep.predict_proba_torch(ann, Xs[i_te])
    probas["val"]["lstm"] = deep.predict_proba_torch(lstm, seq_n[i_va])
    probas["test"]["lstm"] = deep.predict_proba_torch(lstm, seq_n[i_te])

    secs = {n: fm.train_seconds for n, fm in classical.items()}
    secs.update({"ann": ann_fit["seconds"], "lstm": lstm_fit["seconds"]})
    params = {n: fm.params for n, fm in classical.items()}
    params["ann"] = {
        "hidden": dcfg["ann_hidden"],
        "dropout": dcfg["dropout"],
        "epochs_run": ann_fit["epochs_run"],
    }
    params["lstm"] = {"hidden": dcfg["lstm_hidden"], "epochs_run": lstm_fit["epochs_run"]}

    thresholds: dict[str, float] = {}
    for name, p in probas["val"].items():
        thresholds[name] = pick_threshold(y[i_va], p, cfg["min_recall"] + cfg["recall_margin"])
        if name in classical:
            log_run(
                str(art),
                name,
                "cv_train",
                "churn",
                {"roc_auc": classical[name].cv_auc_mean, "roc_auc_std": classical[name].cv_auc_std},
                params[name],
                secs[name],
            )
        log_run(
            str(art),
            name,
            "val",
            "churn",
            classification_metrics(y[i_va], p, thresholds[name]),
            params[name],
            secs[name],
        )

    # ------------------------------------------------------------------ production model
    cands = [m for m in cfg["models"]["production_candidates"] if m in classical]
    production = max(
        cands,
        key=lambda m: classification_metrics(y[i_va], probas["val"][m], thresholds[m])["roc_auc"],
    )
    log.info("Production churn model: %s (threshold %.3f)", production, thresholds[production])

    # ------------------------------------------------------------------ CLV
    clv_res = train_clv_models(data, cfg)
    clv_best = clv_res["models"][clv_res["best"]]
    clv_scaled = clv_best["scaled"]

    # ------------------------------------------------------------------ FINAL TEST EVALUATION (once)
    test_rows = []
    for name, p in probas["test"].items():
        m = classification_metrics(y[i_te], p, thresholds[name])
        log_run(str(art), name, "test", "churn", m, params[name], secs[name])
        test_rows.append({"model": name, **m})
    clv_raw = bool(clv_best.get("raw", False))
    clv_pred_test = predict_clv(
        clv_best["estimator"], (Xs if clv_scaled else X)[i_te], raw=clv_raw, cap=clv_res["cap"]
    )
    clv_test = regression_metrics(clv[i_te], clv_pred_test)
    clv_test["r2_log_scale"] = float(
        regression_metrics(np.log1p(clv[i_te]), np.log1p(clv_pred_test))["r2"]
    )
    log_run(str(art), clv_res["best"], "test", "clv", clv_test)
    for name, r in clv_res["models"].items():
        log_run(str(art), name, "val", "clv", r["val_metrics"], None, r["secs"])

    comparison = (
        pd.DataFrame(test_rows)
        .sort_values(["roc_auc", "recall"], ascending=False)
        .reset_index(drop=True)
    )
    comparison.to_csv(art / "model_comparison.csv", index=False)

    # ------------------------------------------------------------------ persist artifacts
    for name, fm in classical.items():
        joblib.dump(fm.estimator, art / "classical" / f"{name}.joblib")
    joblib.dump(classical[production].estimator, art / "churn_model.joblib")
    joblib.dump(scaler, art / "scaler.joblib")
    joblib.dump(ae_scaler, art / "ae_scaler.joblib")
    joblib.dump(clv_best["estimator"], art / "clv_model.joblib")
    torch.save(
        {
            "state": ann.state_dict(),
            "n_in": Xs.shape[1],
            "hidden": dcfg["ann_hidden"],
            "dropout": dcfg["dropout"],
        },
        art / "ann.pt",
    )
    torch.save(
        {
            "state": lstm.state_dict(),
            "n_features": sequences.shape[2],
            "hidden": dcfg["lstm_hidden"],
            "dropout": dcfg["dropout"],
            "mu": seq_mu,
            "sd": seq_sd,
        },
        art / "lstm.pt",
    )
    torch.save(
        {
            "state": ae_fit["model"].state_dict(),
            "n_in": A.shape[1],
            "hidden": dcfg["ae_hidden"],
            "bottleneck": dcfg["ae_bottleneck"],
            "threshold": ae_fit["threshold"],
        },
        art / "autoencoder.pt",
    )
    X_df.iloc[i_tr].sample(min(1000, len(i_tr)), random_state=seed).to_csv(
        art / "lime_background.csv", index=False
    )
    pd.DataFrame(
        {
            "customer_id": table.index[i_te],
            "y_true": y[i_te],
            **{f"p_{k}": v for k, v in probas["test"].items()},
        }
    ).to_csv(art / "test_predictions.csv", index=False)

    meta = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "feature_columns": FEATURE_COLUMNS,
        "production_model": production,
        "production_threshold": thresholds[production],
        "thresholds": thresholds,
        "clv_model": clv_res["best"],
        "clv_uses_scaled": clv_scaled,
        "clv_raw_target": clv_raw,
        "clv_cap": clv_res["cap"],
        "ae_threshold": ae_fit["threshold"],
        "cutoff_date": cfg["features"]["cutoff_date"],
        "churn_horizon_days": cfg["features"]["churn_horizon_days"],
        "n_customers": int(len(table)),
        "churn_rate": float(y.mean()),
        "test_metrics": {
            r["model"]: {k: v for k, v in r.items() if k != "model"} for r in test_rows
        },
        "clv_test_metrics": clv_test,
        "seed": seed,
    }
    (art / "metadata.json").write_text(json.dumps(meta, indent=2))
    log.info("Artifacts written to %s", art)
    return {
        "meta": meta,
        "comparison": comparison,
        "idx": (i_tr, i_va, i_te),
        "probas_test": probas["test"],
        "log": read_log(str(art)),
    }
