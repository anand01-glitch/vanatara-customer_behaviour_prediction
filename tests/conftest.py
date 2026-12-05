"""Shared fixtures: a tiny end-to-end pipeline run on synthetic data in a temp directory."""

from __future__ import annotations

import os

import pytest

from src.pipeline import run_pipeline
from src.utils.config import load_config

FAST = {
    "data": {
        "source": "synthetic",
        "synthetic": {"n_customers": 500, "start": "2009-12-01", "end": "2011-12-09"},
    },
    "models": {
        "search_iterations": 2,
        "random_forest": {"n_estimators": [50], "max_depth": [4, 6], "min_samples_leaf": [3]},
        "xgboost": {
            "learning_rate": [0.1],
            "max_depth": [3],
            "subsample": [0.8],
            "colsample_bytree": [0.8],
        },
        "lightgbm": {
            "learning_rate": [0.1],
            "num_leaves": [15],
            "subsample": [0.8],
            "colsample_bytree": [0.8],
        },
        "knn": {"n_neighbors": [5, 15]},
        "deep": {"epochs": 6, "patience": 3},
    },
    "cv_folds": 3,
    "segmentation": {"k_range": [4, 5], "gmm_components_range": [2, 3]},
    "log_level": "WARNING",
}


@pytest.fixture(scope="session")
def pipeline_env(tmp_path_factory):
    """Run the full pipeline once into a temp dir and point the app at it."""
    root = tmp_path_factory.mktemp("run")
    paths = {
        k: str(root / k)
        for k in ("raw_dir", "interim_dir", "processed_dir", "artifacts_dir", "docs_dir")
    }
    paths["database_url"] = f"sqlite:///{root / 'test.db'}"
    cfg = load_config(
        overrides={
            **FAST,
            "paths": paths,
            "data": {**FAST["data"], "raw_xlsx": str(root / "none.xlsx")},
        }
    )
    os.environ.pop("DATABASE_URL", None)
    run_pipeline(cfg)
    import yaml

    cfg_file = root / "cfg.yaml"
    cfg_file.write_text(yaml.safe_dump({k: v for k, v in cfg.items()}))
    os.environ["APP_CONFIG"] = str(cfg_file)
    yield cfg
    os.environ.pop("APP_CONFIG", None)
