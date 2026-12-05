"""Customer-level endpoints: SHAP / LIME explanations."""

from __future__ import annotations

from fastapi import APIRouter, Query, Request

from api.routers.predict import load_customer_features
from api.schemas.models import Explanation

router = APIRouter(prefix="/customers", tags=["customers"])


@router.get(
    "/{customer_id}/explain",
    response_model=Explanation,
    summary="Why is this customer flagged? (SHAP or LIME)",
)
def explain_customer(
    customer_id: int, request: Request, method: str = Query("shap", pattern="^(shap|lime)$")
) -> Explanation:
    """Local explanation for one stored customer, with a plain-language summary."""
    row = load_customer_features(request.app.state.engine, customer_id)
    payload = request.app.state.scorer.explain(row, method)
    return Explanation(customer_id=customer_id, **payload)
