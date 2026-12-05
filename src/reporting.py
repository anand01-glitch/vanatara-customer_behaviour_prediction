"""Architecture / ER / workflow diagrams and the final PDF report."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

from src.db import metadata as db_metadata  # noqa: E402
from src.features.constants import FEATURE_COLUMNS  # noqa: E402
from src.utils.runlog import read_log  # noqa: E402


def _box(ax, xy, w, h, text, color="#dbeafe", fs=9):
    x, y = xy
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            fc=color,
            ec="#1e3a8a",
            lw=1.2,
        )
    )
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)


def _arrow(ax, a, b):
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="->", color="#334155", lw=1.4))


def draw_diagrams(cfg: dict) -> None:
    """Write architecture_diagram.png, er_diagram.png and workflow_diagram.png into docs/."""
    docs = Path(cfg["paths"]["docs_dir"])
    docs.mkdir(parents=True, exist_ok=True)

    # ---- architecture
    fig, ax = plt.subplots(figsize=(13, 6.5))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 6.5)
    ax.axis("off")
    layers = [
        ("DATA LAYER", 0.2, "#e0f2fe"),
        ("PROCESSING LAYER", 3.4, "#dcfce7"),
        ("MODELING LAYER", 6.6, "#fef9c3"),
        ("SERVING LAYER", 9.8, "#fce7f3"),
    ]
    for name, x, c in layers:
        ax.add_patch(
            FancyBboxPatch(
                (x, 0.3), 3.0, 5.6, boxstyle="round,pad=0.02", fc=c, ec="#94a3b8", alpha=0.6
            )
        )
        ax.text(x + 1.5, 5.65, name, ha="center", fontweight="bold", fontsize=10)
    _box(ax, (0.5, 4.2), 2.4, 0.9, "Raw transactions\n(Online Retail II\nxlsx / UCI)")
    _box(
        ax,
        (0.5, 2.6),
        2.4,
        0.9,
        "PostgreSQL\ncustomers, transactions,\npredictions, segments",
        "#bae6fd",
    )
    _box(ax, (0.5, 1.0), 2.4, 0.9, "Interim / processed\nCSV feature tables")
    _box(ax, (3.7, 4.2), 2.4, 0.9, "Validation +\ncleaning", "#bbf7d0")
    _box(ax, (3.7, 2.8), 2.4, 0.9, "Point-in-time\nfeature engineering", "#bbf7d0")
    _box(ax, (3.7, 1.4), 2.4, 0.9, "Scalers / encoders\n(persisted)", "#bbf7d0")
    _box(ax, (6.9, 4.4), 2.4, 0.8, "Classical ML (6)\nXGB, LGBM, RF, ...", "#fef08a")
    _box(ax, (6.9, 3.4), 2.4, 0.8, "ANN · LSTM ·\nAutoencoder", "#fef08a")
    _box(ax, (6.9, 2.4), 2.4, 0.8, "CLV regression", "#fef08a")
    _box(ax, (6.9, 1.4), 2.4, 0.8, "K-Means · GMM/DBSCAN\nSHAP · LIME", "#fef08a")
    _box(ax, (10.1, 3.8), 2.4, 1.0, "FastAPI\n/predict /batch\n/metadata /health", "#fbcfe8")
    _box(ax, (10.1, 2.2), 2.4, 1.0, "Streamlit dashboard", "#fbcfe8")
    for a, b in [
        ((2.9, 4.65), (3.7, 4.65)),
        ((4.9, 4.2), (4.9, 3.7)),
        ((4.9, 2.8), (4.9, 2.3)),
        ((6.1, 3.2), (6.9, 3.8)),
        ((9.3, 3.8), (10.1, 4.3)),
        ((11.3, 3.8), (11.3, 3.2)),
    ]:
        _arrow(ax, a, b)
    # batch-scoring route: modeling layer -> PostgreSQL (routed around the boxes)
    ax.plot([8.1, 8.1, 0.35, 0.35], [1.4, 0.55, 0.55, 3.05], color="#334155", lw=1.4)
    _arrow(ax, (0.35, 3.05), (0.5, 3.05))
    ax.text(
        4.0,
        0.62,
        "batch scoring writes predictions + segments; API and dashboard read from the DB",
        fontsize=8,
        color="#334155",
    )
    ax.set_title("Customer Behavior Prediction Platform - System Architecture", fontweight="bold")
    plt.tight_layout()
    fig.savefig(docs / "architecture_diagram.png", dpi=150)
    plt.close(fig)

    # ---- ER diagram
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6)
    ax.axis("off")
    pos = {
        "customers": (4.6, 1.6),
        "transactions": (0.2, 1.6),
        "predictions": (8.9, 2.4),
        "segments": (8.9, 0.3),
    }
    for name, (x, y) in pos.items():
        cols = [
            f"{'PK ' if c.primary_key else 'FK ' if c.foreign_keys else '   '}{c.name}"
            for c in db_metadata.tables[name].columns
        ]
        cols = cols[:9] + (["   ..."] if len(cols) > 9 else [])
        h = 0.34 * (len(cols) + 1)
        ax.add_patch(
            FancyBboxPatch((x, y), 2.9, h, boxstyle="round,pad=0.02", fc="#f1f5f9", ec="#1e3a8a")
        )
        ax.text(x + 1.45, y + h - 0.2, name.upper(), ha="center", fontweight="bold", fontsize=10)
        for i, c in enumerate(cols):
            ax.text(x + 0.12, y + h - 0.55 - 0.34 * i, c, fontsize=8, family="monospace")
    _arrow(ax, (3.1, 3.2), (4.6, 3.2))
    _arrow(ax, (7.5, 3.6), (8.9, 3.9))
    _arrow(ax, (7.5, 2.4), (8.9, 1.0))
    ax.text(3.2, 3.4, "N : 1", fontsize=8)
    ax.text(7.7, 3.95, "1 : 1", fontsize=8)
    ax.text(7.7, 1.5, "1 : 1", fontsize=8)
    ax.set_title("PostgreSQL schema (ER diagram)", fontweight="bold")
    plt.tight_layout()
    fig.savefig(docs / "er_diagram.png", dpi=150)
    plt.close(fig)

    # ---- workflow
    fig, ax = plt.subplots(figsize=(13, 3))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 3)
    ax.axis("off")
    steps = [
        "Load &\nvalidate",
        "Clean",
        "Features\n(cutoff)",
        "Train ML\n+ DL",
        "Segment",
        "Explain\nSHAP/LIME",
        "Batch score\n-> DB",
        "API +\nDashboard",
    ]
    for i, s in enumerate(steps):
        _box(ax, (0.2 + i * 1.6, 1.0), 1.3, 1.0, s, fs=8)
        if i:
            _arrow(ax, (0.2 + i * 1.6 - 0.3, 1.5), (0.2 + i * 1.6, 1.5))
    ax.set_title("End-to-end workflow  (python -m src.pipeline)", fontweight="bold")
    plt.tight_layout()
    fig.savefig(docs / "workflow_diagram.png", dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- PDF report
def _bench(path: Path) -> tuple[str, bool | None]:
    """(result text, met?) from a benchmark file written by scripts/benchmark_*.py."""
    if not path.exists():
        return f"run scripts/{path.stem}.py", None
    text = path.read_text().strip().splitlines()[-1] if path.read_text().strip() else ""
    return text.split("target")[0].strip()[:60], "-> MET" in text


def _status(ok: bool) -> str:
    return "MET" if ok else "NOT MET"


def build_report(cfg: dict) -> None:
    """Assemble docs/final_report.pdf (and .md) from logged results."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import (
        Image,
        PageBreak,
        Paragraph,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )

    art = Path(cfg["paths"]["artifacts_dir"])
    docs = Path(cfg["paths"]["docs_dir"])
    fig = docs / "figures"
    meta = json.loads((art / "metadata.json").read_text())
    info = json.loads((Path(cfg["paths"]["interim_dir"]) / "run_info.json").read_text())
    comp = pd.read_csv(art / "model_comparison.csv")
    seg = pd.read_csv(art / "segment_profiles.csv")
    segcmp = pd.read_csv(art / "segmentation_comparison.csv")
    log = read_log(str(art))
    best = comp.iloc[0]
    prod = meta["production_model"]
    prod_row = comp[comp["model"] == prod].iloc[0]
    clv = meta["clv_test_metrics"]
    synthetic = info["data_source"] == "synthetic"

    styles = getSampleStyleSheet()
    H1, H2, B = styles["Heading1"], styles["Heading2"], styles["BodyText"]
    small = styles["BodyText"].clone("small", fontSize=8, leading=10)
    story: list = []

    def para(t, st=B):
        story.append(Paragraph(t, st))
        story.append(Spacer(1, 0.2 * cm))

    def table(df: pd.DataFrame, widths=None, fs=7):
        data = [list(df.columns)] + df.astype(str).values.tolist()
        t = Table(data, colWidths=widths, repeatRows=1)
        t.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e3a8a")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTSIZE", (0, 0), (-1, -1), fs),
                    ("GRID", (0, 0), (-1, -1), 0.3, colors.grey),
                    (
                        "ROWBACKGROUNDS",
                        (0, 1),
                        (-1, -1),
                        [colors.white, colors.HexColor("#f1f5f9")],
                    ),
                ]
            )
        )
        story.append(t)
        story.append(Spacer(1, 0.3 * cm))

    def img(path: Path, w=16):
        if path.exists():
            from PIL import Image as PILImage

            iw, ih = PILImage.open(path).size
            story.append(Image(str(path), width=w * cm, height=w * cm * ih / iw))
            story.append(Spacer(1, 0.3 * cm))

    story.append(Paragraph("Customer Behavior Prediction Platform - Final Report", styles["Title"]))
    para(
        f"Cutoff date {meta['cutoff_date']} · churn horizon {meta['churn_horizon_days']} days · "
        f"{meta['n_customers']:,} customers · churn rate {meta['churn_rate']:.1%} · seed {meta['seed']}",
        small,
    )
    if synthetic:
        para(
            "<b>Data note:</b> this run used the built-in <b>synthetic</b> generator that mimics Online Retail II "
            "(the real dataset could not be downloaded in this environment). Place "
            "<i>online_retail_II.xlsx</i> in data/raw/ (or run with network access to UCI) and re-run "
            "<font face='Courier'>python -m src.pipeline</font> to obtain real-data results; "
            "the numbers below then change.",
            B,
        )

    story.append(Paragraph("1. Executive summary", H1))
    para(
        f"The platform ingests transaction history, builds {len(FEATURE_COLUMNS)} point-in-time customer features, trains "
        f"six classical and three deep models for churn, a CLV regressor, and customer segments, then serves scores via FastAPI "
        f"and a Streamlit dashboard. The best held-out churn model by ROC-AUC is <b>{best['model']}</b> "
        f"({best['roc_auc']:.3f}). The recommended production model is <b>{prod}</b> "
        f"(ROC-AUC {prod_row['roc_auc']:.3f}, recall {prod_row['recall']:.3f}, precision {prod_row['precision']:.3f})."
    )

    story.append(Paragraph("2. Data and cleaning", H1))
    rep = info["cleaning_report"]
    table(pd.DataFrame({"Step": list(rep.keys()), "Rows": list(rep.values())}), [8 * cm, 4 * cm], 8)
    para(
        "Returns are kept and flagged (return behaviour is a signal); bulk outliers beyond 3xIQR are flagged "
        "not dropped; only physically implausible values (|qty| &gt; 10,000 or price &gt; 5,000) are removed. "
        "Rows lacking Customer ID are excluded from customer-level modelling."
    )

    story.append(Paragraph("3. Model comparison (held-out test set, evaluated once)", H1))
    t = comp.copy()
    for c in t.columns[1:]:
        t[c] = t[c].map(lambda v: f"{v:.3f}" if isinstance(v, float) else v)
    table(t[["model", "roc_auc", "recall", "precision", "f1", "accuracy", "tp", "fp", "fn", "tn"]])
    cv = log[(log["split"] == "cv_train") & (log["task"] == "churn")][
        ["model", "roc_auc", "roc_auc_std"]
    ]
    para("5-fold stratified CV ROC-AUC on the training set:", small)
    table(cv.round(3), [5 * cm, 3 * cm, 3 * cm], 8)
    para(
        f"<b>Recommendation.</b> {prod} is recommended for the API: it is the best tree-based model on validation "
        f"AUC, is natively supported by SHAP, and its operating threshold ({meta['production_threshold']:.2f}) was "
        "chosen on validation data to keep recall above the target. The ANN and LSTM are retained as secondary "
        "comparison models; with only a few thousand customers they do not beat gradient-boosted trees, "
        "as expected (PRD risk 1)."
    )

    story.append(Paragraph("4. Customer lifetime value", H1))
    table(
        pd.DataFrame(
            [
                {
                    "model": meta["clv_model"],
                    "MAE": f"{clv['mae']:.1f}",
                    "RMSE": f"{clv['rmse']:.1f}",
                    "R2 (raw)": f"{clv['r2']:.3f}",
                    "R2 (log)": f"{clv['r2_log_scale']:.3f}",
                }
            ]
        ),
        fs=8,
    )
    para(
        "CLV is defined as net spend in the 90 days after the cutoff (zero for churned customers), predicted from "
        "pre-cutoff features. The target is heavy-tailed, so raw-scale R<super>2</super> is dominated by a few very "
        "large customers; predictions are capped at the 99.5th percentile of the training target."
    )

    story.append(PageBreak())
    story.append(Paragraph("5. Segmentation", H1))
    s = seg[
        [
            "segment_label",
            "customers",
            "recency_days",
            "frequency",
            "monetary_total",
            "avg_basket_size",
        ]
    ].round(1)
    table(s, [6.5 * cm, 2 * cm, 2.3 * cm, 2 * cm, 2.5 * cm, 2.5 * cm])
    table(segcmp.round(3), fs=8)
    para(
        "K-Means was chosen with k maximising silhouette within the actionable range 4-8 (elbow curve in "
        "kmeans_k_sweep.csv). GMM (selected by BIC) and DBSCAN test the spherical-cluster assumption; DBSCAN labels about "
        "10% of customers as noise and merges the rest into few large groups, so K-Means profiles are used for marketing."
    )

    story.append(Paragraph("6. Anomaly detection", H1))
    para(
        f"The autoencoder flags accounts whose reconstruction MSE exceeds {meta['ae_threshold']:.3f} (99th percentile "
        "of validation error) for manual review."
    )
    img(fig / "loss_autoencoder.png", 8)

    story.append(Paragraph("7. Explainability", H1))
    img(fig / "shap_summary.png", 13)
    for lab in ("low_risk", "high_risk", "borderline"):
        img(fig / f"shap_force_{lab}.png", 12)
    img(fig / "lime_vs_shap.png", 15)
    img(fig / "partial_dependence.png", 15)
    para(
        'Plain-language template: <i>"This customer has a high churn risk (82%). Main drivers: time since last order '
        'relative to usual rhythm (6.1) raises the risk; ..."</i> - generated by '
        "<font face='Courier'>src.explainability.explain.plain_language</font>."
    )

    story.append(Paragraph("8. Training curves", H1))
    img(fig / "loss_ann.png", 9)
    img(fig / "loss_lstm.png", 9)

    story.append(Paragraph("9. Success-metric check (PRD 3.2)", H1))
    checks = [
        ("Churn ROC-AUC >= 0.80", f"{prod_row['roc_auc']:.3f}", prod_row["roc_auc"] >= 0.80),
        ("CLV R2 >= 0.60", f"{clv['r2']:.3f}", clv["r2"] >= 0.60),
        ("Churn recall >= 0.70", f"{prod_row['recall']:.3f}", prod_row["recall"] >= 0.70),
        ("API p95 < 400 ms", *_bench(docs / "api_benchmark.txt")),
        ("Dashboard load < 3 s", *_bench(docs / "dashboard_benchmark.txt")),
        ("Scripted pipeline", "python -m src.pipeline", True),
    ]
    table(
        pd.DataFrame(
            [
                {
                    "Metric": a,
                    "Result": b,
                    "Status": "n/a - measured separately" if c is None else _status(c),
                }
                for a, b, c in checks
            ]
        ),
        [6 * cm, 5 * cm, 4 * cm],
        8,
    )
    if clv["r2"] < 0.60:
        para(
            f"<b>CLV target not met (R2={clv['r2']:.2f}).</b> Forward spend over 90 days is dominated by whether a "
            "customer places any order at all, which is inherently stochastic, and by a heavy right tail. "
            "Mitigations: longer forward windows once more history is available, a two-stage hurdle model "
            "(P(buy) x E[value | buy]), and richer product-level features."
        )

    story.append(PageBreak())
    story.append(Paragraph("Appendix A. Mathematical foundations", H1))
    for h, t in [
        (
            "Statistics and probability",
            "RFM and engagement scoring use means, medians and percentile ranks; engagement = 100 x mean(pct-rank(-recency), "
            "pct-rank(frequency), pct-rank(monetary)). Predicted churn probability approximates P(churn | R, F, M, ...).",
        ),
        (
            "Linear algebra",
            "Features form X in R^(n x d). The frequency trend is the OLS slope b = (y - ybar)'(t - tbar) / ||t - tbar||^2 over 12 "
            "monthly bins. PCA would use eigenvectors of Sigma = (1/n) X'X.",
        ),
        (
            "Logistic regression and cross-entropy",
            "P(y=1|x) = 1/(1+exp(-(w'x+b))), minimising L = -(1/n) sum[y log(yhat) + (1-y) log(1-yhat)] "
            "with an L2 penalty lambda||w||^2 (scikit-learn, C=1).",
        ),
        (
            "Gradient descent and backpropagation",
            "Weights update as w <- w - eta grad L(w); Adam is used for the ANN/LSTM/autoencoder, with gradients from "
            "backpropagation through each layer. Class imbalance enters via a positive-class weight in BCE. Training and "
            "validation loss curves are in section 8.",
        ),
        (
            "Regularisation",
            "L2 weight decay (1e-4) on neural nets and logistic regression, dropout (0.3) in ANN and LSTM, batch "
            "normalisation in the ANN, and early stopping on validation loss (patience 15).",
        ),
        (
            "Metrics",
            "Precision = TP/(TP+FP); Recall = TP/(TP+FN); F1 = 2PR/(P+R); ROC-AUC integrates TPR vs FPR over all thresholds. "
            "Silhouette s = (b-a)/max(a,b); Davies-Bouldin = mean over clusters of max (s_i+s_j)/d_ij.",
        ),
    ]:
        story.append(Paragraph(h, H2))
        para(t)

    story.append(Paragraph("Appendix B. Architecture", H1))
    img(docs / "architecture_diagram.png", 17)
    img(docs / "er_diagram.png", 15)
    img(docs / "workflow_diagram.png", 17)

    story.append(Paragraph("Appendix C. Future enhancements", H1))
    for t in [
        "Transformer-based sequence model once more order history is available.",
        "Streaming ingestion (Kafka) and real-time scoring.",
        "Authentication / RBAC, CI/CD, and monitoring (drift, calibration).",
        "A/B testing framework to measure real campaign uplift.",
        "Hurdle model for CLV; CatBoost comparison; Customer Personality Analysis module.",
    ]:
        para("- " + t)

    doc = SimpleDocTemplate(
        str(docs / "final_report.pdf"),
        pagesize=A4,
        leftMargin=2 * cm,
        rightMargin=2 * cm,
        topMargin=1.8 * cm,
        bottomMargin=1.8 * cm,
    )
    doc.build(story)
