"""
Tests for the Decision Engine — compatible with both pytest and unittest.

Run with:
    python -m pytest tests/test_decision_engine.py -v   # if pytest installed
    python tests/test_decision_engine.py                # standalone unittest
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.decision_engine import (
    _churn_tier, _value_tier, _select_campaign,
    _estimate_revenue_lift, _confidence_label,
)
from app.schemas.schemas import CustomerFeatures
from app.utils.config import CHURN_RISK_HIGH, CHURN_RISK_MEDIUM, PROPENSITY_HIGH, PROPENSITY_MEDIUM


# ── Churn tier ──────────────────────────────────────────────────────────────────

class TestChurnTier(unittest.TestCase):

    def test_high_churn_at_threshold(self):
        self.assertEqual(_churn_tier(CHURN_RISK_HIGH), "high_churn")

    def test_high_churn_above_threshold(self):
        self.assertEqual(_churn_tier(0.99), "high_churn")

    def test_medium_churn_at_threshold(self):
        self.assertEqual(_churn_tier(CHURN_RISK_MEDIUM), "medium_churn")

    def test_medium_churn_midrange(self):
        self.assertEqual(_churn_tier(0.30), "medium_churn")

    def test_low_churn(self):
        self.assertEqual(_churn_tier(0.05), "low_churn")

    def test_just_below_medium_is_low(self):
        self.assertEqual(_churn_tier(CHURN_RISK_MEDIUM - 0.001), "low_churn")

    def test_just_below_high_is_medium(self):
        self.assertEqual(_churn_tier(CHURN_RISK_HIGH - 0.001), "medium_churn")


# ── Value tier ──────────────────────────────────────────────────────────────────

class TestValueTier(unittest.TestCase):

    def test_high_value_at_threshold(self):
        self.assertEqual(_value_tier(5000.0), "high_value")

    def test_high_value_above(self):
        self.assertEqual(_value_tier(25000.0), "high_value")

    def test_medium_value_at_threshold(self):
        self.assertEqual(_value_tier(1500.0), "medium_value")

    def test_medium_value_midrange(self):
        self.assertEqual(_value_tier(3000.0), "medium_value")

    def test_low_value(self):
        self.assertEqual(_value_tier(500.0), "low_value")

    def test_zero_is_low_value(self):
        self.assertEqual(_value_tier(0.0), "low_value")


# ── Campaign selection ──────────────────────────────────────────────────────────

class TestSelectCampaign(unittest.TestCase):

    def _call(self, churn=0.1, prop=0.3, uplift=0.0,
              segment="silver", channel="email", days=30):
        return _select_campaign(churn, prop, uplift, segment, channel, days)

    def test_high_churn_routes_retention(self):
        ct, _, _ = self._call(churn=0.75)
        self.assertEqual(ct, "retention_discount")

    def test_high_propensity_uplift_gold_routes_upsell(self):
        ct, _, _ = self._call(churn=0.05, prop=0.80, uplift=0.15, segment="gold")
        self.assertEqual(ct, "upsell_premium")

    def test_high_propensity_uplift_platinum_routes_upsell(self):
        ct, _, _ = self._call(churn=0.05, prop=0.80, uplift=0.15, segment="platinum")
        self.assertEqual(ct, "upsell_premium")

    def test_high_propensity_uplift_bronze_routes_crosssell(self):
        ct, _, _ = self._call(churn=0.05, prop=0.80, uplift=0.15, segment="bronze")
        self.assertEqual(ct, "cross_sell_addon")

    def test_long_absence_routes_reactivation(self):
        ct, _, _ = self._call(churn=0.05, prop=0.10, uplift=-0.01, days=120)
        self.assertEqual(ct, "reactivation")

    def test_medium_churn_routes_loyalty(self):
        ct, _, _ = self._call(churn=0.30, prop=0.15, uplift=0.0, days=20)
        self.assertEqual(ct, "loyalty_reward")

    def test_default_routes_crosssell(self):
        ct, _, _ = self._call(churn=0.05, prop=0.10, uplift=-0.05, days=10)
        self.assertEqual(ct, "cross_sell_addon")

    def test_preferred_channel_respected_when_compatible(self):
        # retention_discount best_channels = ["email", "sms"]
        _, ch, _ = self._call(churn=0.75, channel="email")
        self.assertEqual(ch, "email")

    def test_fallback_channel_when_incompatible(self):
        # retention_discount best_channels = ["email", "sms"] — push not in list
        _, ch, _ = self._call(churn=0.75, channel="push")
        self.assertIn(ch, ("email", "sms"))

    def test_offer_value_is_positive(self):
        _, _, offer = self._call()
        self.assertGreater(offer, 0)

    def test_high_churn_gets_max_offer(self):
        # High churn should pick the highest offer in the catalogue
        from app.utils.config import CAMPAIGN_CATALOGUE
        _, _, offer = self._call(churn=0.75)
        max_offer = max(CAMPAIGN_CATALOGUE["retention_discount"]["offer_values"])
        self.assertEqual(offer, max_offer)

    def test_churn_priority_beats_propensity(self):
        # Even with high propensity, high churn should take priority
        ct, _, _ = self._call(churn=0.75, prop=0.85, uplift=0.20, segment="gold")
        self.assertEqual(ct, "retention_discount")


# ── Revenue lift ────────────────────────────────────────────────────────────────

class TestRevenueLift(unittest.TestCase):

    def test_positive_inputs_positive_output(self):
        lift = _estimate_revenue_lift(0.6, 0.1, 20)
        self.assertGreater(lift, 0)

    def test_negative_uplift_clamped_to_zero(self):
        lift = _estimate_revenue_lift(0.3, -0.9, 15)
        self.assertGreaterEqual(lift, 0)

    def test_higher_propensity_higher_lift(self):
        low  = _estimate_revenue_lift(0.1, 0.05, 20)
        high = _estimate_revenue_lift(0.9, 0.05, 20)
        self.assertGreater(high, low)

    def test_higher_offer_value_higher_lift(self):
        low  = _estimate_revenue_lift(0.5, 0.05, 5)
        high = _estimate_revenue_lift(0.5, 0.05, 50)
        self.assertGreater(high, low)

    def test_zero_propensity_zero_uplift_zero_lift(self):
        lift = _estimate_revenue_lift(0.0, 0.0, 20)
        self.assertEqual(lift, 0.0)

    def test_return_is_float(self):
        lift = _estimate_revenue_lift(0.5, 0.1, 15)
        self.assertIsInstance(lift, float)


# ── Confidence label ────────────────────────────────────────────────────────────

class TestConfidenceLabel(unittest.TestCase):

    def test_strong_signals_high(self):
        label = _confidence_label(0.9, 0.2, 0.8)
        self.assertEqual(label, "high")

    def test_weak_signals_low(self):
        label = _confidence_label(0.05, -0.1, 0.05)
        self.assertEqual(label, "low")

    def test_moderate_is_medium_or_high(self):
        label = _confidence_label(0.5, 0.06, 0.1)
        self.assertIn(label, ("medium", "high"))

    def test_valid_labels_only(self):
        for p in [0.1, 0.5, 0.8]:
            for u in [-0.05, 0.1]:
                for c in [0.05, 0.35, 0.7]:
                    label = _confidence_label(p, u, c)
                    self.assertIn(label, ("low", "medium", "high"))


# ── Schema validation ───────────────────────────────────────────────────────────

class TestCustomerSchema(unittest.TestCase):

    def _base(self, **overrides):
        data = dict(
            customer_id="TEST001", age=35, tenure_months=24, monthly_spend=150.0,
            login_frequency_30d=10, support_calls_90d=1, products_owned=3,
            nps_score=8, segment="gold", preferred_channel="email",
            days_since_last_purchase=14, customer_lifetime_value=3600.0,
        )
        data.update(overrides)
        return data

    def test_valid_customer_creates_ok(self):
        c = CustomerFeatures(**self._base())
        self.assertEqual(c.customer_id, "TEST001")

    def test_segment_normalised_to_lowercase(self):
        c = CustomerFeatures(**self._base(segment="GOLD"))
        self.assertEqual(c.segment, "gold")

    def test_channel_normalised_to_lowercase(self):
        c = CustomerFeatures(**self._base(preferred_channel="EMAIL"))
        self.assertEqual(c.preferred_channel, "email")

    def test_invalid_segment_raises(self):
        with self.assertRaises((ValueError, Exception)):
            CustomerFeatures(**self._base(segment="diamond"))

    def test_invalid_channel_raises(self):
        with self.assertRaises((ValueError, Exception)):
            CustomerFeatures(**self._base(preferred_channel="carrier_pigeon"))

    def test_age_below_min_raises(self):
        with self.assertRaises((ValueError, Exception)):
            CustomerFeatures(**self._base(age=15))

    def test_age_above_max_raises(self):
        with self.assertRaises((ValueError, Exception)):
            CustomerFeatures(**self._base(age=120))

    def test_nps_above_max_raises(self):
        with self.assertRaises((ValueError, Exception)):
            CustomerFeatures(**self._base(nps_score=11))

    def test_nps_below_min_raises(self):
        with self.assertRaises((ValueError, Exception)):
            CustomerFeatures(**self._base(nps_score=-1))

    def test_model_dump_returns_dict(self):
        c = CustomerFeatures(**self._base())
        d = c.model_dump()
        self.assertIsInstance(d, dict)
        self.assertIn("customer_id", d)

    def test_all_valid_segments_accepted(self):
        for seg in ("bronze", "silver", "gold", "platinum"):
            c = CustomerFeatures(**self._base(segment=seg))
            self.assertEqual(c.segment, seg)

    def test_all_valid_channels_accepted(self):
        for ch in ("email", "push", "sms", "in_app"):
            c = CustomerFeatures(**self._base(preferred_channel=ch))
            self.assertEqual(c.preferred_channel, ch)


if __name__ == "__main__":
    # Run with: python tests/test_decision_engine.py -v
    unittest.main(verbosity=2)
