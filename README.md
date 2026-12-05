# Customer Behavior Prediction Platform

Churn risk, 90-day customer value (CLV), anomaly flags and business-readable segments for a
retail / e-commerce business, built end-to-end from the Vantara Retail Solutions PRD (v1.0):
data pipeline → point-in-time features → 6 classical + 3 deep models → segmentation →
SHAP/LIME explanations → FastAPI + PostgreSQL → Streamlit dashboard → Docker.

> **Data note.** The real dataset ([Online Retail II, UCI #502](https://archive.ics.uci.edu/dataset/502/online+retail+ii),
> CC BY 4.0, Chen D. 2012) could not be downloaded in the environment this project was built in.
> The loader therefore tries `data/raw/online_retail_II.xlsx` → `ucimlrepo` → **a built-in synthetic
> generator with the same schema and the same data-quality problems** (missing customer IDs,
> cancellations, zero prices, admin codes, duplicates). All numbers below come from the synthetic
> run; re-run on the real data to get real results (see *Using the real dataset*).

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate     # Python 3.10+
pip install -r requirements.txt
python -m src.pipeline            # data → features → train → segment → explain → score (DB) → report
uvicorn api.main:app --reload     # API + Swagger docs at http://localhost:8000/docs
streamlit run frontend/dashboard.py   # dashboard at http://localhost:8501
```

The full pipeline takes ~70 s on the synthetic data. Run a subset with
`python -m src.pipeline --stages data features`.

### Docker (one command)

```bash
cp .env.example .env          # set a real POSTGRES_PASSWORD; .env is git-ignored
docker-compose up --build
```

Starts PostgreSQL → a one-shot `pipeline` job (trains if no artifacts exist, then batch-scores into
PostgreSQL) → the API (`:8000`) → the dashboard (`:8501`). All configuration is via environment variables.
*(The compose file was validated for syntax but Docker itself was not available in the build sandbox, so
please run it once on your machine.)*

### Using the real dataset

Either drop `online_retail_II.xlsx` into `data/raw/` (Option A in the PRD), or let `ucimlrepo` fetch it
(Option B – automatic when the network allows). Set `data.source: xlsx` in `config/config.yaml` to
fail loudly instead of falling back to synthetic data. The pipeline uses `data.original` from
`fetch_ucirepo` (not `data.features`, which omits the invoice and customer keys).

## What the pipeline does

| Stage | Module | Output |
|---|---|---|
| `data` | `src/data/` | schema + null-rate + date-range validation (fails loudly), cleaning → `data/interim/` |
| `features` | `src/features/builder.py` | 33 customer features, churn + 90-day value labels, order sequences → `data/processed/` |
| `train` | `src/models/` | 6 classical models, ANN, LSTM, autoencoder, CLV regressors → `models_artifacts/` |
| `segment` | `src/segmentation/` | K-Means (k via silhouette + elbow sweep), GMM and DBSCAN comparison, named segments |
| `explain` | `src/explainability/` | SHAP summary, 3 individual SHAP plots, LIME-vs-SHAP, PDPs → `docs/figures/` |
| `score` | `src/scoring.py`, `src/db.py` | batch-scores everyone into `customers / transactions / predictions / segments` |
| `report` | `src/reporting.py` | architecture / ER / workflow diagrams and `docs/final_report.pdf` |

**Key design decisions**

* **Point-in-time discipline.** Features use only rows with `invoice_date < cutoff` (2011-09-09). Churn =
  no purchase in the next 90 days; CLV target = net spend in that same window. `tests/test_features.py`
  proves that appending post-cutoff transactions changes no feature or sequence.
* **Fair evaluation.** Fixed seed, stratified 70/15/15 split shared by all models, 5-fold stratified CV on
  the training set only, XGBoost/ANN early stopping on validation, **test set scored exactly once** at the end.
  Every run is appended to `models_artifacts/experiment_log.jsonl`; `model_comparison.csv` and the report are
  regenerated from it.
* **Decision threshold** chosen on validation: the highest-precision threshold reaching recall ≥ 0.75
  (0.70 target + 0.05 buffer for test shrinkage). Class imbalance is handled with class weights.
* **Production model** = best validation ROC-AUC among XGBoost / LightGBM / Random Forest (tree models, so SHAP is exact).

## Results (synthetic data run, held-out test set, n = 430)

| Model | ROC-AUC | Recall | Precision | F1 |
|---|---|---|---|---|
| **XGBoost (production)** | **0.848** | 0.742 | 0.653 | 0.695 |
| Random forest | 0.846 | 0.768 | 0.633 | 0.694 |
| LSTM | 0.844 | 0.716 | 0.638 | 0.675 |
| LightGBM | 0.843 | 0.781 | 0.640 | 0.703 |
| Decision tree | 0.835 | 0.729 | 0.661 | 0.693 |
| ANN | 0.826 | 0.735 | 0.588 | 0.653 |
| Logistic regression | 0.824 | 0.748 | 0.641 | 0.690 |
| KNN | 0.811 | 0.755 | 0.552 | 0.638 |

PRD success metrics: **ROC-AUC ≥ 0.80 ✔** · **recall ≥ 0.70 ✔** · **API p95 < 400 ms ✔** (29 ms, in-process,
`docs/api_benchmark.txt`) · **dashboard < 3 s ✔** (2.3 s cold, `docs/dashboard_benchmark.txt`) ·
**CLV R² ≥ 0.60 ✘ (0.548)** – explained in the report: 90-day forward spend is dominated by whether a
customer buys at all and has a heavy right tail; a hurdle model (P(buy) × E[value | buy]) is the first
thing to try. Because the data are synthetic, treat all figures as a demonstration of the machinery.

## API

```bash
curl -X POST localhost:8000/predict -H 'content-type: application/json' \
  -d '{"recency_days": 120, "frequency": 4, "monetary_total": 650, "gap_mean": 45}'
curl -F file=@customers.csv 'localhost:8000/predict/batch?format=csv'
curl localhost:8000/predict/12351               # stored prediction (PostgreSQL)
curl 'localhost:8000/customers/12351/explain?method=lime'
curl localhost:8000/model/metadata ; curl localhost:8000/health
```

Only `recency_days`, `frequency` and `monetary_total` are required; everything else is derived or
defaulted. Malformed records return HTTP 422 with a per-field error list. Batch CSVs need those three columns.

## Dashboard

Segmentation view (filters: segment, country, value tier) · churn leaderboard ranked by
churn probability × spend · monthly revenue with a 3-month trend×seasonality forecast ·
per-customer SHAP/LIME explanation with a plain-language sentence · CSV upload for batch scoring with
CSV/PDF download. Bulk views read from the database; explanations and batch scoring call the API.

## Quality gates

```bash
pytest --cov=src --cov=api      # 19 tests, 96 % coverage (≥ 70 % required), incl. leakage tests
ruff check . && black --check . # zero errors
```

Configuration lives in `config/config.yaml` (paths, hyper-parameter grids, thresholds, seed). Secrets come
only from environment variables / `.env`.

## Repository layout

Follows PRD §15. Additions (documented as required): `src/pipeline.py`, `src/scoring.py`, `src/db.py`,
`src/reporting.py` (orchestration/serving glue), `scripts/` (benchmarks, notebook generator), `Makefile`,
`pyproject.toml` (ruff/black/pytest config), `.env.example`, `docs/figures/`, `docs/workflow_diagram.png`.

## Scope notes and deviations from the PRD

* **Not implemented:** Transformer model, streaming ingestion, auth/CI-CD, A/B framework (all out of scope
  in PRD §4.2); CatBoost and the Customer Personality dataset (optional); hierarchical-clustering dendrogram
  (optional); a *next-purchase-category* target (the LSTM predicts churn from order sequences instead);
  the recorded walkthrough video (needs a human); SMOTE (class weights used instead, which the PRD allows).
* K-Means `k` is the silhouette maximiser **within 4–8** – a documented business constraint, since k = 2
  scores highest on silhouette but is useless for marketing (see `kmeans_k_sweep.csv`).
* CLV predictions are capped at the training target's 99.5th percentile to stop extreme feature vectors
  from producing absurd extrapolations.
* PRD calls for "force plots"; SHAP waterfall plots are used for the three individual customers (same
  information, renders reliably as static images).
* MongoDB alternative and React front-end were not built (PostgreSQL + Streamlit are the PRD defaults).
