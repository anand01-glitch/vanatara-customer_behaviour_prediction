"""Health-check and model-metadata endpoints."""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Request
from sqlalchemy import text

from api.schemas.models import HealthResponse

router = APIRouter(tags=["meta"])


@router.get("/health", response_model=HealthResponse, summary="Liveness / readiness check")
def health(request: Request) -> HealthResponse:
    """Report whether models are loaded and the database is reachable."""
    db_status = "ok"
    try:
        with request.app.state.engine.connect() as conn:
            conn.execute(text("SELECT 1"))
    except Exception as exc:  # noqa: BLE001
        db_status = f"unavailable: {type(exc).__name__}"
    return HealthResponse(
        status="ok",
        model_loaded=request.app.state.scorer is not None,
        database=db_status,
        time=datetime.now(timezone.utc),
    )


@router.get("/model/metadata", summary="Model versions, thresholds and test metrics")
def model_metadata(request: Request) -> dict:
    """Return metadata of the production model bundle."""
    return request.app.state.scorer.metadata()
