"""Measure Streamlit dashboard render time headlessly (PRD target: < 3 s for the full segment view)."""

from __future__ import annotations

import time
from pathlib import Path

from streamlit.testing.v1 import AppTest

from src.utils.config import load_config

SCRIPT = Path(__file__).resolve().parents[1] / "frontend" / "dashboard.py"


def main() -> None:
    """Cold and warm render times -> docs/dashboard_benchmark.txt."""
    t = time.perf_counter()
    at = AppTest.from_file(str(SCRIPT), default_timeout=120).run()
    cold = time.perf_counter() - t
    assert not at.exception
    t = time.perf_counter()
    at.run()
    warm = time.perf_counter() - t
    text = (
        f"Dashboard full render (all tabs, DB reads): cold={cold:.2f}s warm(cached)={warm:.2f}s  "
        f"target <3s -> {'MET' if cold < 3 else 'NOT MET (cold)'}\n"
    )
    print(text)
    (Path(load_config()["paths"]["docs_dir"]) / "dashboard_benchmark.txt").write_text(text)


if __name__ == "__main__":
    main()
