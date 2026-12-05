"""FastAPI application entry point.

Run locally:  uvicorn api.main:app --reload
Swagger docs: http://localhost:8000/docs
"""

from __future__ import annotations

import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from api.routers import customers, meta, predict
from src import db
from src.scoring import Scorer
from src.utils.config import load_config
from src.utils.logging_utils import get_logger


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load config, models and DB engine once at startup."""
    cfg = load_config()
    app.state.cfg = cfg
    app.state.log = get_logger("api", cfg["log_level"])
    app.state.engine = db.get_engine(cfg["paths"]["database_url"])
    app.state.scorer = Scorer(cfg["paths"]["artifacts_dir"])
    app.state.log.info(
        "API ready (production model: %s)", app.state.scorer.meta["production_model"]
    )
    yield


app = FastAPI(
    title="Customer Behavior Prediction API",
    version="1.0.0",
    description="Churn risk, CLV, anomaly flags and segments for retail customers.",
    lifespan=lifespan,
)
app.include_router(meta.router)
app.include_router(predict.router)
app.include_router(customers.router)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Structured request logging with latency."""
    start = time.perf_counter()
    response = await call_next(request)
    ms = (time.perf_counter() - start) * 1000
    request.app.state.log.info(
        "%s %s -> %d (%.1f ms)", request.method, request.url.path, response.status_code, ms
    )
    return response


@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    """Return readable validation errors for malformed customer records."""
    errors = [
        {"field": ".".join(str(p) for p in e["loc"] if p != "body"), "message": e["msg"]}
        for e in exc.errors()
    ]
    request.app.state.log.warning("Validation failure on %s: %s", request.url.path, errors)
    return JSONResponse(
        status_code=422, content={"detail": "Invalid customer record", "errors": errors}
    )
