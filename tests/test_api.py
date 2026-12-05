"""Integration tests: pipeline artifacts + FastAPI service + dashboard smoke test."""

from __future__ import annotations

import io

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.features.constants import FEATURE_COLUMNS


@pytest.fixture()
def client(pipeline_env):
    from api.main import app

    with TestClient(app) as c:
        yield c


def test_pipeline_artifacts_exist(pipeline_env):
    from pathlib import Path

    art = Path(pipeline_env["paths"]["artifacts_dir"])
    for name in (
        "churn_model.joblib",
        "scaler.joblib",
        "clv_model.joblib",
        "ann.pt",
        "lstm.pt",
        "autoencoder.pt",
        "segmentation.joblib",
        "model_comparison.csv",
        "metadata.json",
        "experiment_log.jsonl",
    ):
        assert (art / name).exists(), name
    comp = pd.read_csv(art / "model_comparison.csv")
    assert {
        "xgboost",
        "lightgbm",
        "random_forest",
        "logistic_regression",
        "decision_tree",
        "knn",
        "ann",
        "lstm",
    } == set(comp["model"])
    docs = Path(pipeline_env["paths"]["docs_dir"])
    for name in ("architecture_diagram.png", "er_diagram.png", "final_report.pdf"):
        assert (docs / name).exists(), name


def test_comparison_table_matches_log(pipeline_env):
    from src.utils.runlog import read_log

    art = pipeline_env["paths"]["artifacts_dir"]
    log = read_log(art)
    test_log = log[(log["split"] == "test") & (log["task"] == "churn")].set_index("model")[
        "roc_auc"
    ]
    comp = pd.read_csv(f"{art}/model_comparison.csv").set_index("model")["roc_auc"]
    for m in comp.index:
        assert comp[m] == pytest.approx(test_log[m], abs=1e-3)


def test_health_and_metadata(client):
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["model_loaded"] and h["database"] == "ok"
    meta = client.get("/model/metadata").json()
    assert meta["production_model"] in {"xgboost", "lightgbm", "random_forest"}
    assert 0 < meta["production_threshold"] < 1


def test_single_prediction(client):
    r = client.post(
        "/predict",
        json={"recency_days": 400, "frequency": 1, "monetary_total": 120.0, "customer_id": 7},
    )
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["churn_probability"] <= 1 and body["customer_id"] == 7
    assert body["segment_label"]
    hi = client.post(
        "/predict",
        json={
            "recency_days": 5,
            "frequency": 20,
            "monetary_total": 5000.0,
            "gap_mean": 20,
            "orders_last_90d": 4,
        },
    ).json()
    assert hi["churn_probability"] < body["churn_probability"]


def test_malformed_record_gives_clear_error(client):
    r = client.post("/predict", json={"recency_days": -1, "frequency": 0, "bogus": 1})
    assert r.status_code == 422
    fields = {e["field"] for e in r.json()["errors"]}
    assert {"recency_days", "frequency", "monetary_total", "bogus"} <= fields


def test_batch_csv(client):
    csv = "customer_id,recency_days,frequency,monetary_total\n1,10,5,500\n2,400,1,50\n"
    r = client.post(
        "/predict/batch", files={"file": ("c.csv", io.BytesIO(csv.encode()), "text/csv")}
    )
    assert r.status_code == 200 and r.json()["n_rows"] == 2
    r = client.post(
        "/predict/batch?format=csv", files={"file": ("c.csv", io.BytesIO(csv.encode()), "text/csv")}
    )
    assert "churn_probability" in r.text.splitlines()[0]
    bad = client.post(
        "/predict/batch", files={"file": ("c.csv", io.BytesIO(b"a,b\n1,2\n"), "text/csv")}
    )
    assert bad.status_code == 422 and "recency_days" in bad.json()["detail"]
    empty = client.post("/predict/batch", files={"file": ("c.csv", io.BytesIO(b""), "text/csv")})
    assert empty.status_code == 400


def test_stored_prediction_and_explanations(client, pipeline_env):
    cid = int(
        pd.read_csv(f"{pipeline_env['paths']['processed_dir']}/customer_features.csv")[
            "customer_id"
        ].iloc[3]
    )
    assert client.get(f"/predict/{cid}").status_code == 200
    assert client.get("/predict/999999999").status_code == 404
    shap_r = client.get(f"/customers/{cid}/explain").json()
    assert shap_r["method"] == "shap" and "churn risk" in shap_r["summary"]
    assert len(shap_r["contributions"]) == 10
    lime_r = client.get(f"/customers/{cid}/explain?method=lime").json()
    assert lime_r["method"] == "lime" and lime_r["contributions"]
    assert client.get("/customers/999999999/explain").status_code == 404


def test_database_schema_and_counts(pipeline_env):
    from src import db

    eng = db.get_engine(pipeline_env["paths"]["database_url"])
    n = {
        t: int(db.read_sql(eng, f"SELECT COUNT(*) AS n FROM {t}")["n"][0])
        for t in ("customers", "transactions", "predictions", "segments")
    }
    assert n["customers"] == n["predictions"] == n["segments"] > 100
    assert n["transactions"] > n["customers"]


def test_scorer_feature_alignment(pipeline_env):
    from src.scoring import Scorer

    s = Scorer(pipeline_env["paths"]["artifacts_dir"])
    assert s.features == FEATURE_COLUMNS


def test_dashboard_smoke(pipeline_env):
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    script = Path(__file__).resolve().parents[1] / "frontend" / "dashboard.py"
    at = AppTest.from_file(str(script), default_timeout=120).run()
    assert not at.exception
    assert len(at.metric) == 4
