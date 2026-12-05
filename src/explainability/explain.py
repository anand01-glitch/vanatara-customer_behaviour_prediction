"""SHAP / LIME / PDP explainability plus a plain-language explanation template."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402
from lime.lime_tabular import LimeTabularExplainer  # noqa: E402
from sklearn.inspection import PartialDependenceDisplay  # noqa: E402

from src.features.constants import FRIENDLY_NAMES  # noqa: E402


def _shap_matrix(explainer, X) -> np.ndarray:
    vals = explainer.shap_values(X)
    if isinstance(vals, list):
        vals = vals[1]
    vals = np.asarray(vals)
    if vals.ndim == 3:
        vals = vals[:, :, 1]
    return vals


def plain_language(contribs: list[dict], probability: float, top_n: int = 3) -> str:
    """Translate the strongest contributions into a sentence a marketer can read."""
    risk_word = "high" if probability >= 0.6 else "moderate" if probability >= 0.35 else "low"
    ups = [c for c in contribs if c["contribution"] > 0][:top_n]
    downs = [c for c in contribs if c["contribution"] < 0][:2]
    parts = [f"This customer has a {risk_word} churn risk ({probability:.0%})."]
    if ups:
        reasons = "; ".join(
            f"{FRIENDLY_NAMES.get(c['feature'], c['feature'].replace('_', ' '))} "
            f"({_fmt(c['value'])}) raises the risk"
            for c in ups
        )
        parts.append(f"Main drivers: {reasons}.")
    if downs:
        reasons = ", ".join(
            f"{FRIENDLY_NAMES.get(c['feature'], c['feature'].replace('_', ' '))} ({_fmt(c['value'])})"
            for c in downs
        )
        parts.append(f"Protective factors: {reasons}.")
    return " ".join(parts)


def _fmt(v: float) -> str:
    return f"{v:,.0f}" if abs(v) >= 100 else f"{v:,.2f}"


class Explainer:
    """Serving-time explainer wrapping SHAP (tree) and LIME for the production model."""

    def __init__(self, model, feature_names: list[str], background: pd.DataFrame):
        self.model = model
        self.feature_names = feature_names
        self.shap = shap.TreeExplainer(model)
        self._lime = LimeTabularExplainer(
            background[feature_names].to_numpy(),
            feature_names=feature_names,
            class_names=["retained", "churn"],
            mode="classification",
            random_state=0,
        )

    def shap_contribs(self, X: pd.DataFrame) -> list[list[dict]]:
        """Per-row SHAP contributions sorted by absolute impact."""
        vals = _shap_matrix(self.shap, X[self.feature_names])
        out = []
        for i in range(len(X)):
            items = [
                {"feature": f, "value": float(X.iloc[i][f]), "contribution": float(vals[i, j])}
                for j, f in enumerate(self.feature_names)
            ]
            out.append(sorted(items, key=lambda d: -abs(d["contribution"])))
        return out

    def lime_contribs(self, row: pd.DataFrame, num_features: int = 8) -> list[dict]:
        """LIME local explanation for a single row."""
        exp = self._lime.explain_instance(
            row[self.feature_names].to_numpy()[0],
            self.model.predict_proba,
            num_features=num_features,
            num_samples=1500,
        )
        return [{"rule": rule, "contribution": float(w)} for rule, w in exp.as_list()]

    def explain(self, row: pd.DataFrame, method: str = "shap") -> dict:
        """Full explanation payload for one customer."""
        proba = float(self.model.predict_proba(row[self.feature_names])[0, 1])
        shap_c = self.shap_contribs(row)[0]
        payload = {
            "churn_probability": proba,
            "method": method,
            "summary": plain_language(shap_c, proba),
        }
        payload["contributions"] = shap_c[:10] if method == "shap" else self.lime_contribs(row)
        return payload


def global_explanations(
    model,
    X_sample: pd.DataFrame,
    X_all_test: pd.DataFrame,
    proba_test: np.ndarray,
    background: pd.DataFrame,
    out_dir: str,
) -> dict:
    """Produce SHAP summary, 3 individual explanations, LIME comparison and PDPs."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    names = list(X_sample.columns)
    explainer = shap.TreeExplainer(model)
    vals = _shap_matrix(explainer, X_sample)

    plt.figure()
    shap.summary_plot(vals, X_sample, show=False, max_display=15)
    plt.tight_layout()
    plt.savefig(out / "shap_summary.png", dpi=130)
    plt.close("all")
    importance = pd.Series(np.abs(vals).mean(axis=0), index=names).sort_values(ascending=False)
    importance.to_csv(out / "shap_importance.csv", header=["mean_abs_shap"])

    # representative customers: lowest risk, highest risk, closest to 0.5
    order = {
        "low_risk": int(np.argmin(proba_test)),
        "high_risk": int(np.argmax(proba_test)),
        "borderline": int(np.argmin(np.abs(proba_test - 0.5))),
    }
    base = float(np.ravel(explainer.expected_value)[-1])
    lime_cmp = {}
    ex = Explainer(model, names, background)
    for label, i in order.items():
        row = X_all_test.iloc[[i]]
        v = _shap_matrix(explainer, row)[0]
        plt.figure()
        shap.plots.waterfall(
            shap.Explanation(
                values=v, base_values=base, data=row.iloc[0].to_numpy(), feature_names=names
            ),
            show=False,
            max_display=10,
        )
        plt.tight_layout()
        plt.savefig(out / f"shap_force_{label}.png", dpi=130)
        plt.close("all")
        lime_cmp[label] = {"customer_index": i, "probability": float(proba_test[i])}
    # LIME vs SHAP for the borderline customer
    row = X_all_test.iloc[[order["borderline"]]]
    lime_c = ex.lime_contribs(row, num_features=8)
    shap_c = ex.shap_contribs(row)[0][:8]
    lime_cmp["lime_example"] = lime_c
    lime_cmp["shap_same_customer"] = shap_c
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].barh([c["feature"] for c in shap_c][::-1], [c["contribution"] for c in shap_c][::-1])
    axes[0].set_title("SHAP (borderline customer)")
    axes[1].barh([c["rule"] for c in lime_c][::-1], [c["contribution"] for c in lime_c][::-1])
    axes[1].set_title("LIME (same customer)")
    plt.tight_layout()
    plt.savefig(out / "lime_vs_shap.png", dpi=130)
    plt.close("all")

    # partial dependence for the top 3 features
    top3 = list(importance.index[:3])
    fig, ax = plt.subplots(figsize=(12, 3.6))
    PartialDependenceDisplay.from_estimator(model, X_sample, top3, ax=ax)
    plt.tight_layout()
    plt.savefig(out / "partial_dependence.png", dpi=130)
    plt.close("all")
    return {"top_features": top3, "importance": importance.head(15).to_dict(), "examples": lime_cmp}
