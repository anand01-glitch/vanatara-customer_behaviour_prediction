"""Pydantic request/response models."""

from __future__ import annotations

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field

from src.features.constants import CATEGORIES


class CustomerFeatures(BaseModel):
    """Customer feature record for a single prediction.

    Only recency, frequency and total spend are required; every other field is optional and is
    derived or defaulted server-side (see ``api.routers.predict.complete_features``).
    """

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "recency_days": 120,
                "frequency": 4,
                "monetary_total": 650.0,
                "gap_mean": 45.0,
                "country": "United Kingdom",
            }
        },
    )

    customer_id: Optional[int] = Field(
        None, description="Optional identifier echoed in the response"
    )
    recency_days: float = Field(..., ge=0, description="Days since last purchase")
    frequency: int = Field(..., ge=1, description="Number of distinct orders")
    monetary_total: float = Field(..., ge=0, description="Total gross spend")
    monetary_avg: Optional[float] = Field(None, ge=0)
    clv_historical: Optional[float] = None
    avg_basket_size: float = Field(0.0, ge=0)
    tenure_days: Optional[float] = Field(None, ge=0)
    freq_trend: float = 0.0
    gap_mean: float = Field(0.0, ge=0, description="Mean days between orders")
    gap_var: float = Field(0.0, ge=0)
    seasonal_concentration: float = Field(0.0, ge=0, le=1)
    return_rate: float = Field(0.0, ge=0, le=1)
    discount_sensitivity: float = Field(0.0, ge=0, le=1)
    orders_last_90d: float = Field(0.0, ge=0)
    spend_last_90d: float = Field(0.0, ge=0)
    engagement_score: float = Field(50.0, ge=0, le=100)
    country: str = "United Kingdom"
    cat_share_bags: float = Field(0.0, ge=0, le=1)
    cat_share_lighting: float = Field(0.0, ge=0, le=1)
    cat_share_cards_wrap: float = Field(0.0, ge=0, le=1)
    cat_share_kitchen: float = Field(0.0, ge=0, le=1)
    cat_share_candles_home: float = Field(0.0, ge=0, le=1)
    cat_share_toys_games: float = Field(0.0, ge=0, le=1)
    cat_share_christmas: float = Field(0.0, ge=0, le=1)
    cat_share_garden: float = Field(0.0, ge=0, le=1)
    cat_share_jewellery: float = Field(0.0, ge=0, le=1)
    cat_share_other: float = Field(0.0, ge=0, le=1)


assert all(f"cat_share_{c}" in CustomerFeatures.model_fields for c in CATEGORIES)


class Prediction(BaseModel):
    """Scoring result for one customer."""

    customer_id: Optional[int] = None
    churn_probability: float
    churn_flag: bool
    clv_pred: float
    anomaly_score: float
    is_anomaly: bool
    risk_score: float
    segment_id: Optional[int] = None
    segment_label: Optional[str] = None


class BatchResponse(BaseModel):
    """Batch scoring result."""

    n_rows: int
    n_flagged: int
    predictions: list[Prediction]


class Contribution(BaseModel):
    """One feature contribution to a prediction."""

    feature: Optional[str] = None
    rule: Optional[str] = None
    value: Optional[float] = None
    contribution: float


class Explanation(BaseModel):
    """SHAP/LIME explanation payload."""

    customer_id: Optional[int] = None
    churn_probability: float
    method: str
    summary: str
    contributions: list[Contribution]


class HealthResponse(BaseModel):
    """Health-check response."""

    status: str
    model_loaded: bool
    database: str
    time: datetime
