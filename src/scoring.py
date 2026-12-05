"""Inference: load persisted artifacts and score customer feature tables."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
import torch

from src.explainability.explain import Explainer
from src.features.builder import ensure_feature_columns
from src.features.constants import FEATURE_COLUMNS
from src.models import deep
from src.models.clv import predict_clv
from src.models.train import ae_transform
from src.segmentation.cluster import assign_segments


class Scorer:
    """Loads all artifacts once and exposes ``score`` / ``explain``."""

    def __init__(self, artifacts_dir: str):
        art = Path(artifacts_dir)
        if not (art / "metadata.json").exists():
            raise FileNotFoundError(f"No trained artifacts found in {art}. Run the pipeline first.")
        self.art = art
        self.meta = json.loads((art / "metadata.json").read_text())
        self.features = self.meta["feature_columns"]
        self.model = joblib.load(art / "churn_model.joblib")
        self.scaler = joblib.load(art / "scaler.joblib")
        self.threshold = float(self.meta["production_threshold"])
        self.clv_model = joblib.load(art / "clv_model.joblib")
        self.clv_scaled = bool(self.meta["clv_uses_scaled"])
        ae = torch.load(art / "autoencoder.pt", weights_only=False)
        self.ae = deep.AutoEncoder(ae["n_in"], ae["hidden"], ae["bottleneck"])
        self.ae.load_state_dict(ae["state"])
        self.ae.eval()
        self.ae_threshold = float(ae["threshold"])
        self.ae_scaler = joblib.load(art / "ae_scaler.joblib")
        seg_path = art / "segmentation.joblib"
        self.seg = joblib.load(seg_path) if seg_path.exists() else None
        background = pd.read_csv(art / "lime_background.csv")
        self.explainer = Explainer(self.model, self.features, background)

    def score(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return churn probability/flag, CLV, anomaly score and segment for each row."""
        X = ensure_feature_columns(df)[self.features].astype(float)
        proba = self.model.predict_proba(X)[:, 1]
        Xs = self.scaler.transform(X)
        clv = predict_clv(
            self.clv_model,
            Xs if self.clv_scaled else X.to_numpy(),
            raw=bool(self.meta.get("clv_raw_target", False)),
            cap=self.meta.get("clv_cap"),
        )
        err = deep.reconstruction_error(self.ae, self.ae_scaler.transform(ae_transform(X)))
        out = pd.DataFrame(
            {
                "churn_probability": proba,
                "churn_flag": (proba >= self.threshold).astype(int),
                "clv_pred": clv,
                "anomaly_score": err,
                "is_anomaly": (err > self.ae_threshold).astype(int),
                "risk_score": proba * X["monetary_total"].clip(lower=0).to_numpy(),
            },
            index=df.index,
        )
        if self.seg is not None:
            seg = assign_segments(X, self.seg["kmeans"], self.seg["scaler"], self.seg["names"])
            out["segment_id"], out["segment_label"] = (
                seg["segment_id"].to_numpy(),
                seg["segment_label"].to_numpy(),
            )
        out["scored_at"] = datetime.now(timezone.utc).replace(tzinfo=None)
        return out

    def explain(self, row: pd.DataFrame, method: str = "shap") -> dict:
        """SHAP or LIME explanation for one customer row."""
        return self.explainer.explain(
            ensure_feature_columns(row)[self.features].astype(float), method
        )

    def metadata(self) -> dict:
        """Model metadata for the API."""
        return {
            k: self.meta[k]
            for k in (
                "created_utc",
                "production_model",
                "production_threshold",
                "clv_model",
                "cutoff_date",
                "churn_horizon_days",
                "n_customers",
                "churn_rate",
                "test_metrics",
                "clv_test_metrics",
                "seed",
            )
        } | {"n_features": len(FEATURE_COLUMNS)}
