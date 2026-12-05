"""JSON-lines experiment log so the comparison table can be regenerated from logs."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

LOG_NAME = "experiment_log.jsonl"


def log_run(
    artifacts_dir: str,
    model: str,
    split: str,
    task: str,
    metrics: dict,
    params: dict | None = None,
    train_seconds: float | None = None,
) -> None:
    """Append one model run (parameters, metrics, training time) to the experiment log."""
    row = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "task": task,
        "model": model,
        "split": split,
        "train_seconds": None if train_seconds is None else round(train_seconds, 2),
        "params": params or {},
        **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in metrics.items()},
    }
    path = Path(artifacts_dir) / LOG_NAME
    with open(path, "a") as fh:
        fh.write(json.dumps(row, default=str) + "\n")


def read_log(artifacts_dir: str) -> pd.DataFrame:
    """Read the experiment log (empty frame if absent)."""
    path = Path(artifacts_dir) / LOG_NAME
    if not path.exists():
        return pd.DataFrame()
    return pd.read_json(path, lines=True)


def reset_log(artifacts_dir: str) -> None:
    """Delete the log (called at the start of a full training run)."""
    path = Path(artifacts_dir) / LOG_NAME
    if path.exists():
        path.unlink()
