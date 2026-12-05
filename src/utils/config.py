"""Configuration loader: YAML config with absolute path resolution and env overrides."""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _deep_update(base: dict, override: dict) -> dict:
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


def load_config(
    path: str | os.PathLike | None = None, overrides: dict | None = None
) -> dict[str, Any]:
    """Load the YAML config, apply ``overrides`` and resolve relative paths to absolute ones.

    Resolution order for the file: explicit ``path`` > ``APP_CONFIG`` env var > config/config.yaml.
    ``DATABASE_URL`` and ``MODEL_ARTIFACT_DIR`` environment variables override the YAML values.
    """
    cfg_path = Path(path or os.environ.get("APP_CONFIG") or PROJECT_ROOT / "config" / "config.yaml")
    if not cfg_path.is_absolute():
        cfg_path = PROJECT_ROOT / cfg_path
    with open(cfg_path) as fh:
        cfg = yaml.safe_load(fh)
    if overrides:
        cfg = _deep_update(copy.deepcopy(cfg), overrides)

    for key, value in cfg["paths"].items():
        if key == "database_url":
            continue
        p = Path(value)
        cfg["paths"][key] = str(p if p.is_absolute() else PROJECT_ROOT / p)
    raw_xlsx = Path(cfg["data"]["raw_xlsx"])
    cfg["data"]["raw_xlsx"] = str(raw_xlsx if raw_xlsx.is_absolute() else PROJECT_ROOT / raw_xlsx)

    db_url = os.environ.get("DATABASE_URL")
    if db_url:
        cfg["paths"]["database_url"] = db_url
    elif cfg["paths"]["database_url"].startswith("sqlite:///") and not cfg["paths"][
        "database_url"
    ].startswith("sqlite:////"):
        rel = cfg["paths"]["database_url"].replace("sqlite:///", "")
        cfg["paths"]["database_url"] = f"sqlite:///{PROJECT_ROOT / rel}"
    art = os.environ.get("MODEL_ARTIFACT_DIR")
    if art:
        p = Path(art)
        cfg["paths"]["artifacts_dir"] = str(p if p.is_absolute() else PROJECT_ROOT / p)
    cfg["log_level"] = os.environ.get("LOG_LEVEL", cfg.get("log_level", "INFO"))
    return cfg
