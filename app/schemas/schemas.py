"""
Schemas for request/response objects.

Uses dataclasses (stdlib) as the primary definition, with optional Pydantic
BaseModel compatibility when pydantic is installed.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Any

try:
    from pydantic import BaseModel, field_validator
    _PYDANTIC = True
except ImportError:
    _PYDANTIC = False


# ── Input schemas ────────────────────────────────────────────────────────────────

@dataclass
class CustomerFeatures:
    customer_id: str
    age: int
    tenure_months: int
    monthly_spend: float
    login_frequency_30d: int
    support_calls_90d: int
    products_owned: int
    nps_score: int
    segment: str
    preferred_channel: str
    days_since_last_purchase: int
    customer_lifetime_value: float

    VALID_SEGMENTS = {"bronze", "silver", "gold", "platinum"}
    VALID_CHANNELS = {"email", "push", "sms", "in_app"}

    def __post_init__(self):
        self.segment = self.segment.lower()
        self.preferred_channel = self.preferred_channel.lower()
        if self.segment not in self.VALID_SEGMENTS:
            raise ValueError(f"segment must be one of {self.VALID_SEGMENTS}, got '{self.segment}'")
        if self.preferred_channel not in self.VALID_CHANNELS:
            raise ValueError(f"preferred_channel must be one of {self.VALID_CHANNELS}, got '{self.preferred_channel}'")
        if not (18 <= self.age <= 100):
            raise ValueError(f"age must be between 18 and 100, got {self.age}")
        if not (0 <= self.nps_score <= 10):
            raise ValueError(f"nps_score must be between 0 and 10, got {self.nps_score}")

    def model_dump(self) -> dict:
        return asdict(self)


@dataclass
class BatchScoringRequest:
    customers: List[CustomerFeatures]


@dataclass
class ModelScores:
    propensity_score: float
    churn_score: float
    uplift_score: float

    def model_dump(self) -> dict:
        return asdict(self)


@dataclass
class OfferRecommendation:
    campaign_type: str
    campaign_label: str
    description: str
    recommended_channel: str
    recommended_offer_value: int
    expected_revenue_lift: float
    confidence: str

    def model_dump(self) -> dict:
        return asdict(self)


@dataclass
class ExplainabilityResult:
    top_features: Dict[str, float]
    decision_rationale: str

    def model_dump(self) -> dict:
        return asdict(self)


@dataclass
class CustomerDecision:
    customer_id: str
    scores: ModelScores
    recommendation: OfferRecommendation
    explainability: ExplainabilityResult
    risk_tier: str
    value_tier: str

    def model_dump(self) -> dict:
        return {
            "customer_id": self.customer_id,
            "scores": self.scores.model_dump(),
            "recommendation": self.recommendation.model_dump(),
            "explainability": self.explainability.model_dump(),
            "risk_tier": self.risk_tier,
            "value_tier": self.value_tier,
        }


@dataclass
class BatchScoringResponse:
    results: List[CustomerDecision]
    total_customers: int
    high_churn_count: int
    high_propensity_count: int


@dataclass
class TrainingResult:
    model_name: str
    roc_auc: float
    pr_auc: float
    accuracy: float
    message: str
    feature_importances: Optional[Dict[str, float]] = None

    def model_dump(self) -> dict:
        return asdict(self)


@dataclass
class HealthResponse:
    status: str
    models_loaded: Dict[str, bool]
    version: str

    def model_dump(self) -> dict:
        return asdict(self)
