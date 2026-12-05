"""In-process latency benchmark for POST /predict (PRD target: p95 < 400 ms)."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from api.main import app
from src.utils.config import load_config

PAYLOAD = {
    "recency_days": 120,
    "frequency": 4,
    "monetary_total": 650.0,
    "gap_mean": 45.0,
    "orders_last_90d": 1,
    "country": "United Kingdom",
}


def main(n: int = 300) -> None:
    """Send ``n`` sequential requests and write p50/p95/p99 to docs/api_benchmark.txt."""
    with TestClient(app) as client:
        for _ in range(10):  # warm-up
            client.post("/predict", json=PAYLOAD)
        lat = []
        for _ in range(n):
            t = time.perf_counter()
            r = client.post("/predict", json=PAYLOAD)
            lat.append((time.perf_counter() - t) * 1000)
            assert r.status_code == 200
    p50, p95, p99 = np.percentile(lat, [50, 95, 99])
    text = (
        f"POST /predict, {n} sequential requests (in-process, single worker)\n"
        f"p50={p50:.1f} ms  p95={p95:.1f} ms  p99={p99:.1f} ms  target p95<400 ms -> "
        f"{'MET' if p95 < 400 else 'NOT MET'}\n"
    )
    print(text)
    out = Path(load_config()["paths"]["docs_dir"]) / "api_benchmark.txt"
    out.write_text(text)


if __name__ == "__main__":
    main()
