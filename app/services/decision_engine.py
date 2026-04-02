"""
Decision Engine

Combines propensity, churn, and uplift scores with business rules
to produce a personalized offer recommendation for each customer.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Optional

from app.utils.config import (
    CHURN_RISK_HIGH,
    CHURN_RISK_MEDIUM,
    PROPENSITY_HIGH,
    PROPENSITY_MEDIUM,
    UPLIFT_POSITIVE,
    CAMPAIGN_CATALOGUE,
)
from app.schemas.schemas import (
    CustomerDecision,
    ModelScores,
    OfferRecommendation,
    ExplainabilityResult,
)
from app.models.score import score_propensity, score_churn, score_uplift
from app.services.explainability import (
    explain_propensity,
    explain_churn,
    build_decision_rationale,
)


# ── Tier logic ──────────────────────────────────────────────────────────────────

def _churn_tier(score: float) -> str:
    if score >= CHURN_RISK_HIGH:
        return "high_churn"
    elif score >= CHURN_RISK_MEDIUM:
        return "medium_churn"
    return "low_churn"


def _value_tier(clv: float) -> str:
    if clv >= 5000:
        return "high_value"
    elif clv >= 1500:
        return "medium_value"
    return "low_value"


# ── Campaign selection ──────────────────────────────────────────────────────────

def _select_campaign(
    churn_score: float,
    propensity_score: float,
    uplift_score: float,
    segment: str,
    preferred_channel: str,
    days_since_last_purchase: int,
) -> tuple[str, str, int]:
    """
    Returns (campaign_type, channel, offer_value).

    Business rules (priority order):
    1. High churn → retention_discount
    2. High propensity + positive uplift → upsell_premium (gold/platinum) or cross_sell_addon
    3. Long since last purchase → reactivation
    4. Medium churn → loyalty_reward
    5. Default → cross_sell_addon
    """
    if churn_score >= CHURN_RISK_HIGH:
        campaign_type = "retention_discount"
    elif propensity_score >= PROPENSITY_HIGH and uplift_score >= UPLIFT_POSITIVE:
        campaign_type = "upsell_premium" if segment in ("gold", "platinum") else "cross_sell_addon"
    elif days_since_last_purchase > 90:
        campaign_type = "reactivation"
    elif churn_score >= CHURN_RISK_MEDIUM:
        campaign_type = "loyalty_reward"
    else:
        campaign_type = "cross_sell_addon"

    catalogue_entry = CAMPAIGN_CATALOGUE[campaign_type]

    # Channel: respect preferred channel if it's in best_channels, else pick first best
    best_channels = catalogue_entry["best_channels"]
    channel = preferred_channel if preferred_channel in best_channels else best_channels[0]

    # Offer value: higher churn / higher value → higher offer
    offer_options = catalogue_entry["offer_values"]
    if churn_score >= CHURN_RISK_HIGH or propensity_score >= PROPENSITY_HIGH:
        offer_value = offer_options[-1]  # max offer
    elif churn_score >= CHURN_RISK_MEDIUM or propensity_score >= PROPENSITY_MEDIUM:
        offer_value = offer_options[len(offer_options) // 2]  # mid offer
    else:
        offer_value = offer_options[0]  # min offer

    return campaign_type, channel, offer_value


def _estimate_revenue_lift(
    propensity_score: float,
    uplift_score: float,
    offer_value: int,
) -> float:
    """Estimate expected incremental revenue: uplift * offer_value * avg_basket_multiplier."""
    avg_basket_multiplier = 4.5
    base_lift = max(propensity_score, 0.0) * offer_value * avg_basket_multiplier
    incremental = max(uplift_score, 0.0) * offer_value * avg_basket_multiplier
    return round((base_lift + incremental) / 2, 2)


def _confidence_label(propensity: float, uplift: float, churn: float) -> str:
    score = 0
    if propensity >= PROPENSITY_HIGH:
        score += 2
    elif propensity >= PROPENSITY_MEDIUM:
        score += 1
    if uplift >= UPLIFT_POSITIVE:
        score += 1
    if churn >= CHURN_RISK_HIGH:
        score += 1
    if score >= 3:
        return "high"
    elif score >= 1:
        return "medium"
    return "low"


# ── Main decision function ──────────────────────────────────────────────────────

def decide(customer_df: pd.DataFrame) -> list[CustomerDecision]:
    """
    Core decision engine.

    Args:
        customer_df: DataFrame with one or more customers.

    Returns:
        List of CustomerDecision objects, one per row.
    """
    propensity_scores = score_propensity(customer_df)
    churn_scores = score_churn(customer_df)
    uplift_scores = score_uplift(customer_df)

    shap_propensity = explain_propensity(customer_df)
    # Use propensity explanations as primary driver (most interpretable for sales use case)

    decisions = []
    for i, row in customer_df.iterrows():
        idx = list(customer_df.index).index(i)
        p_score = float(propensity_scores[idx])
        c_score = float(churn_scores[idx])
        u_score = float(uplift_scores[idx])

        campaign_type, channel, offer_value = _select_campaign(
            churn_score=c_score,
            propensity_score=p_score,
            uplift_score=u_score,
            segment=str(row.get("segment", "bronze")),
            preferred_channel=str(row.get("preferred_channel", "email")),
            days_since_last_purchase=int(row.get("days_since_last_purchase", 30)),
        )

        catalogue_entry = CAMPAIGN_CATALOGUE[campaign_type]
        revenue_lift = _estimate_revenue_lift(p_score, u_score, offer_value)
        confidence = _confidence_label(p_score, u_score, c_score)

        top_features = {k: round(float(v), 4) for k, v in shap_propensity[idx].items()}
        rationale = build_decision_rationale(
            churn_score=c_score,
            propensity_score=p_score,
            uplift_score=u_score,
            top_features=top_features,
            campaign_type=campaign_type,
        )

        decision = CustomerDecision(
            customer_id=str(row.get("customer_id", f"CUST{idx:05d}")),
            scores=ModelScores(
                propensity_score=round(p_score, 4),
                churn_score=round(c_score, 4),
                uplift_score=round(u_score, 4),
            ),
            recommendation=OfferRecommendation(
                campaign_type=campaign_type,
                campaign_label=catalogue_entry["label"],
                description=catalogue_entry["description"],
                recommended_channel=channel,
                recommended_offer_value=offer_value,
                expected_revenue_lift=revenue_lift,
                confidence=confidence,
            ),
            explainability=ExplainabilityResult(
                top_features=top_features,
                decision_rationale=rationale,
            ),
            risk_tier=_churn_tier(c_score),
            value_tier=_value_tier(float(row.get("customer_lifetime_value", 0))),
        )
        decisions.append(decision)

    return decisions
