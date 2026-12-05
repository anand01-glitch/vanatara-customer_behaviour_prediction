"""Streamlit dashboard for Marketing / Retention teams.

Bulk views read pre-computed scores from the database (no model calls on page load);
individual explanations and ad-hoc batch scoring go through the FastAPI service.

Run:  streamlit run frontend/dashboard.py
"""

from __future__ import annotations

import io
import os
import sys
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import db  # noqa: E402
from src.utils.config import load_config  # noqa: E402

API_URL = os.environ.get("API_URL", "http://localhost:8000").rstrip("/")

st.set_page_config(page_title="Customer Behavior Platform", page_icon="📈", layout="wide")


@st.cache_resource
def get_engine():
    """Shared SQLAlchemy engine."""
    return db.get_engine(load_config()["paths"]["database_url"])


@st.cache_data(ttl=300, show_spinner=False)
def load_customers() -> pd.DataFrame:
    """Customers joined with predictions and segments (single query)."""
    return db.read_sql(
        get_engine(),
        """
        SELECT c.customer_id, c.country, c.recency_days, c.frequency, c.monetary_total,
               c.engagement_score, c.value_tier, p.churn_probability, p.churn_flag, p.clv_pred,
               p.is_anomaly, p.risk_score, s.segment_id, s.segment_label
        FROM customers c
        JOIN predictions p ON p.customer_id = c.customer_id
        JOIN segments s ON s.customer_id = c.customer_id""",
    )


@st.cache_data(ttl=300, show_spinner=False)
def load_monthly_revenue() -> pd.DataFrame:
    """Monthly net revenue aggregated from transactions."""
    tx = db.read_sql(get_engine(), "SELECT invoice_date, line_total FROM transactions")
    tx["invoice_date"] = pd.to_datetime(tx["invoice_date"])
    m = (
        tx.set_index("invoice_date")["line_total"]
        .resample("MS")
        .sum()
        .rename("revenue")
        .reset_index()
    )
    last = tx["invoice_date"].max()
    if last.day < 28 and len(m):  # drop trailing partial month
        m = m.iloc[:-1]
    return m


def forecast(monthly: pd.DataFrame, periods: int = 3) -> pd.DataFrame:
    """Linear trend x seasonal index forecast (simple overlay, not a production forecaster)."""
    y = monthly["revenue"].to_numpy(dtype=float)
    t = np.arange(len(y))
    slope, intercept = np.polyfit(t, y, 1)
    trend = intercept + slope * t
    months = monthly["invoice_date"].dt.month.to_numpy()
    ratio = (
        pd.Series(y / np.where(trend == 0, 1, trend)).groupby(months).mean()
        if len(y) >= 24
        else pd.Series(dtype=float)
    )
    future_dates = pd.date_range(
        monthly["invoice_date"].iloc[-1] + pd.offsets.MonthBegin(1), periods=periods, freq="MS"
    )
    ft = np.arange(len(y), len(y) + periods)
    vals = [
        (intercept + slope * i) * float(ratio.get(d.month, 1.0))
        for i, d in zip(ft, future_dates, strict=True)
    ]
    return pd.DataFrame({"invoice_date": future_dates, "revenue": np.clip(vals, 0, None)})


def pdf_report(df: pd.DataFrame, title: str) -> bytes:
    """Small PDF summary (top rows + key stats) built with matplotlib."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    buf = io.BytesIO()
    with PdfPages(buf) as pdf:
        fig, ax = plt.subplots(figsize=(11.7, 8.3))
        ax.axis("off")
        ax.set_title(title, fontsize=14, fontweight="bold")
        head = df.head(25).round(3)
        tbl = ax.table(
            cellText=head.values, colLabels=list(head.columns), loc="upper center", fontsize=6
        )
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(6)
        tbl.scale(1, 1.2)
        pdf.savefig(fig)
        plt.close(fig)
    return buf.getvalue()


def api_get(path: str, **params):
    """GET the API; returns (json, error)."""
    try:
        r = httpx.get(f"{API_URL}{path}", params=params, timeout=60)
        if r.status_code != 200:
            return None, f"{r.status_code}: {r.text[:200]}"
        return r.json(), None
    except Exception as exc:  # noqa: BLE001
        return None, f"API unreachable at {API_URL} ({type(exc).__name__})"


st.title("📈 Customer Behavior Prediction")
try:
    cust = load_customers()
except Exception as exc:  # noqa: BLE001
    st.error(f"Database not ready: {exc}. Run `python -m src.pipeline` first.")
    st.stop()

with st.sidebar:
    st.header("Filters")
    segs = sorted(cust["segment_label"].unique())
    sel_seg = st.multiselect("Segment", segs, default=segs)
    countries = sorted(cust["country"].unique())
    sel_country = st.multiselect("Country", countries, default=countries)
    tiers = ["high", "mid", "low"]
    sel_tier = st.multiselect("Value tier", tiers, default=tiers)
view = cust[
    cust["segment_label"].isin(sel_seg)
    & cust["country"].isin(sel_country)
    & cust["value_tier"].isin(sel_tier)
]

k1, k2, k3, k4 = st.columns(4)
k1.metric("Customers", f"{len(view):,}")
k2.metric("Flagged at-risk", f"{int(view['churn_flag'].sum()):,}")
k3.metric("Avg churn probability", f"{view['churn_probability'].mean():.1%}" if len(view) else "-")
k4.metric(
    "Revenue at risk (hist. spend)",
    f"£{view.loc[view['churn_flag'] == 1, 'monetary_total'].sum():,.0f}",
)

tab_seg, tab_risk, tab_rev, tab_exp, tab_batch = st.tabs(
    ["Segments", "Churn leaderboard", "Revenue trends", "Explain a customer", "Batch scoring"]
)

with tab_seg:
    if view.empty:
        st.info("No customers match the filters.")
    else:
        prof = (
            view.groupby("segment_label")
            .agg(
                customers=("customer_id", "count"),
                avg_recency=("recency_days", "mean"),
                avg_frequency=("frequency", "mean"),
                avg_spend=("monetary_total", "mean"),
                avg_churn_prob=("churn_probability", "mean"),
            )
            .round(2)
            .reset_index()
        )
        c1, c2 = st.columns([1, 1])
        c1.plotly_chart(
            px.pie(
                prof,
                names="segment_label",
                values="customers",
                hole=0.45,
                title="Customers per segment",
            ),
            width="stretch",
        )
        c2.plotly_chart(
            px.scatter(
                view,
                x="recency_days",
                y="monetary_total",
                color="segment_label",
                log_y=True,
                opacity=0.6,
                title="Recency vs spend",
            ),
            width="stretch",
        )
        st.dataframe(prof, width="stretch", hide_index=True)

with tab_risk:
    st.caption(
        "Ranked by churn probability x historical spend: high-value, high-risk customers first."
    )
    top_n = st.slider("Rows", 10, 200, 30)
    board = view.sort_values("risk_score", ascending=False).head(top_n)[
        [
            "customer_id",
            "segment_label",
            "country",
            "churn_probability",
            "monetary_total",
            "recency_days",
            "frequency",
            "clv_pred",
            "risk_score",
            "is_anomaly",
        ]
    ]
    st.dataframe(
        board.style.format(
            {
                "churn_probability": "{:.1%}",
                "monetary_total": "{:,.0f}",
                "clv_pred": "{:,.0f}",
                "risk_score": "{:,.0f}",
                "recency_days": "{:.0f}",
            }
        ),
        width="stretch",
        hide_index=True,
    )
    st.download_button(
        "Download leaderboard (CSV)", board.to_csv(index=False), "churn_leaderboard.csv"
    )
    st.download_button(
        "Download leaderboard (PDF)",
        pdf_report(board, "Churn risk leaderboard"),
        "churn_leaderboard.pdf",
    )

with tab_rev:
    monthly = load_monthly_revenue()
    fc = forecast(monthly)
    fig = px.line(
        monthly, x="invoice_date", y="revenue", title="Monthly net revenue with 3-month forecast"
    )
    fig.add_scatter(
        x=fc["invoice_date"],
        y=fc["revenue"],
        mode="lines+markers",
        name="forecast",
        line=dict(dash="dash"),
    )
    st.plotly_chart(fig, width="stretch")

with tab_exp:
    cid = st.number_input(
        "Customer ID", min_value=0, value=int(cust["customer_id"].iloc[0]), step=1
    )
    method = st.radio("Method", ["shap", "lime"], horizontal=True)
    if st.button("Explain"):
        data, err = api_get(f"/customers/{int(cid)}/explain", method=method)
        if err:
            st.error(err)
        else:
            st.success(data["summary"])
            ex = pd.DataFrame(data["contributions"])
            label = "feature" if method == "shap" else "rule"
            ex = ex.sort_values("contribution")
            st.plotly_chart(
                px.bar(
                    ex,
                    x="contribution",
                    y=label,
                    orientation="h",
                    title=f"{method.upper()} contributions (positive = raises churn risk)",
                ),
                width="stretch",
            )

with tab_batch:
    st.caption(
        "CSV needs columns recency_days, frequency, monetary_total (optional: customer_id and others)."
    )
    up = st.file_uploader("Upload customers CSV", type="csv")
    if up is not None:
        try:
            r = httpx.post(
                f"{API_URL}/predict/batch",
                params={"format": "csv"},
                files={"file": (up.name, up.getvalue(), "text/csv")},
                timeout=120,
            )
        except Exception as exc:  # noqa: BLE001
            st.error(f"API unreachable at {API_URL} ({type(exc).__name__})")
        else:
            if r.status_code != 200:
                st.error(r.json().get("detail", r.text))
            else:
                res = pd.read_csv(io.StringIO(r.text))
                st.dataframe(res, width="stretch", hide_index=True)
                st.download_button("Download results (CSV)", r.text, "batch_scores.csv")
                st.download_button(
                    "Download results (PDF)",
                    pdf_report(res, "Batch scoring results"),
                    "batch_scores.pdf",
                )
