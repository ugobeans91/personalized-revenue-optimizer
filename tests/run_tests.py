"""
Standalone test runner — works with stdlib unittest (no pytest needed).
Mirrors the pytest test suite in tests/test_decision_engine.py.
"""
import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.decision_engine import (
    _churn_tier, _value_tier, _select_campaign,
    _estimate_revenue_lift, _confidence_label,
)
from app.schemas.schemas import CustomerFeatures
from app.utils.config import CHURN_RISK_HIGH, CHURN_RISK_MEDIUM, PROPENSITY_HIGH


# ── Fixtures helper ──────────────────────────────────────────────────────────────
def _base() -> dict:
    return dict(
        customer_id="TEST001", age=35, tenure_months=24, monthly_spend=150.0,
        login_frequency_30d=10, support_calls_90d=1, products_owned=3,
        nps_score=8, segment="gold", preferred_channel="email",
        days_since_last_purchase=14, customer_lifetime_value=3600.0,
    )


# ── Churn tier ───────────────────────────────────────────────────────────────────
class TestChurnTier(unittest.TestCase):
    def test_high_churn_at_threshold(self):
        self.assertEqual(_churn_tier(CHURN_RISK_HIGH), "high_churn")

    def test_high_churn_above_threshold(self):
        self.assertEqual(_churn_tier(0.99), "high_churn")

    def test_medium_churn_at_threshold(self):
        self.assertEqual(_churn_tier(CHURN_RISK_MEDIUM), "medium_churn")

    def test_medium_churn_in_range(self):
        self.assertEqual(_churn_tier(0.30), "medium_churn")

    def test_low_churn(self):
        self.assertEqual(_churn_tier(0.05), "low_churn")

    def test_just_below_medium(self):
        self.assertEqual(_churn_tier(CHURN_RISK_MEDIUM - 0.001), "low_churn")


# ── Value tier ───────────────────────────────────────────────────────────────────
class TestValueTier(unittest.TestCase):
    def test_high_value(self):
        self.assertEqual(_value_tier(5000.0), "high_value")

    def test_medium_value(self):
        self.assertEqual(_value_tier(3000.0), "medium_value")

    def test_low_value(self):
        self.assertEqual(_value_tier(500.0), "low_value")

    def test_boundary_high(self):
        self.assertEqual(_value_tier(5000.0), "high_value")

    def test_boundary_medium(self):
        self.assertEqual(_value_tier(1500.0), "medium_value")


# ── Campaign selection ────────────────────────────────────────────────────────────
class TestSelectCampaign(unittest.TestCase):
    def _call(self, **kw):
        defaults = dict(
            churn_score=0.1, propensity_score=0.2, uplift_score=0.0,
            segment="silver", preferred_channel="email", days_since_last_purchase=20,
        )
        defaults.update(kw)
        return _select_campaign(**defaults)

    def test_high_churn_gets_retention(self):
        ct, _, _ = self._call(churn_score=0.75)
        self.assertEqual(ct, "retention_discount")

    def test_high_propensity_uplift_gold_gets_upsell(self):
        ct, _, _ = self._call(propensity_score=0.8, uplift_score=0.1, segment="gold", churn_score=0.1)
        self.assertEqual(ct, "upsell_premium")

    def test_high_propensity_uplift_bronze_gets_crosssell(self):
        ct, _, _ = self._call(propensity_score=0.8, uplift_score=0.1, segment="bronze", churn_score=0.1)
        self.assertEqual(ct, "cross_sell_addon")

    def test_long_absence_gets_reactivation(self):
        ct, _, _ = self._call(days_since_last_purchase=120, churn_score=0.1, propensity_score=0.2)
        self.assertEqual(ct, "reactivation")

    def test_medium_churn_gets_loyalty(self):
        ct, _, _ = self._call(churn_score=0.30, propensity_score=0.2)
        self.assertEqual(ct, "loyalty_reward")

    def test_default_gets_crosssell(self):
        ct, _, _ = self._call(churn_score=0.05, propensity_score=0.1, uplift_score=-0.01)
        self.assertEqual(ct, "cross_sell_addon")

    def test_preferred_channel_respected_for_retention(self):
        _, ch, _ = self._call(churn_score=0.75, preferred_channel="email")
        self.assertEqual(ch, "email")

    def test_incompatible_channel_falls_back(self):
        # retention_discount best_channels = ["email","sms"]; in_app not in there
        _, ch, _ = self._call(churn_score=0.75, preferred_channel="in_app")
        self.assertIn(ch, ("email", "sms"))

    def test_offer_value_positive(self):
        _, _, ov = self._call()
        self.assertGreater(ov, 0)


# ── Revenue lift ─────────────────────────────────────────────────────────────────
class TestRevenueLift(unittest.TestCase):
    def test_positive_inputs_positive_lift(self):
        self.assertGreater(_estimate_revenue_lift(0.6, 0.1, 20), 0)

    def test_negative_uplift_clamped_to_zero(self):
        self.assertGreaterEqual(_estimate_revenue_lift(0.3, -0.5, 15), 0)

    def test_higher_propensity_higher_lift(self):
        low  = _estimate_revenue_lift(0.2, 0.05, 20)
        high = _estimate_revenue_lift(0.8, 0.05, 20)
        self.assertGreater(high, low)

    def test_higher_offer_value_higher_lift(self):
        low  = _estimate_revenue_lift(0.5, 0.05, 5)
        high = _estimate_revenue_lift(0.5, 0.05, 50)
        self.assertGreater(high, low)


# ── Confidence label ──────────────────────────────────────────────────────────────
class TestConfidenceLabel(unittest.TestCase):
    def test_strong_signals_high(self):
        self.assertEqual(_confidence_label(0.9, 0.2, 0.8), "high")

    def test_weak_signals_low(self):
        self.assertEqual(_confidence_label(0.1, -0.1, 0.1), "low")

    def test_moderate_not_low(self):
        self.assertIn(_confidence_label(0.5, 0.06, 0.1), ("medium", "high"))


# ── Schema validation ─────────────────────────────────────────────────────────────
class TestCustomerSchema(unittest.TestCase):
    def test_valid_customer(self):
        c = CustomerFeatures(**_base())
        self.assertEqual(c.customer_id, "TEST001")

    def test_invalid_segment_raises(self):
        d = _base(); d["segment"] = "diamond"
        with self.assertRaises(ValueError):
            CustomerFeatures(**d)

    def test_invalid_channel_raises(self):
        d = _base(); d["preferred_channel"] = "carrier_pigeon"
        with self.assertRaises(ValueError):
            CustomerFeatures(**d)

    def test_age_too_low_raises(self):
        d = _base(); d["age"] = 15
        with self.assertRaises(ValueError):
            CustomerFeatures(**d)

    def test_age_too_high_raises(self):
        d = _base(); d["age"] = 150
        with self.assertRaises(ValueError):
            CustomerFeatures(**d)

    def test_nps_out_of_range_raises(self):
        d = _base(); d["nps_score"] = 11
        with self.assertRaises(ValueError):
            CustomerFeatures(**d)

    def test_segment_normalised_to_lowercase(self):
        d = _base(); d["segment"] = "GOLD"
        c = CustomerFeatures(**d)
        self.assertEqual(c.segment, "gold")

    def test_channel_normalised_to_lowercase(self):
        d = _base(); d["preferred_channel"] = "EMAIL"
        c = CustomerFeatures(**d)
        self.assertEqual(c.preferred_channel, "email")

    def test_model_dump_returns_dict(self):
        c = CustomerFeatures(**_base())
        dump = c.model_dump()
        self.assertIsInstance(dump, dict)
        self.assertIn("customer_id", dump)


if __name__ == "__main__":
    loader  = unittest.TestLoader()
    suite   = unittest.TestSuite()
    for cls in [
        TestChurnTier, TestValueTier, TestSelectCampaign,
        TestRevenueLift, TestConfidenceLabel, TestCustomerSchema,
    ]:
        suite.addTests(loader.loadTestsFromTestCase(cls))

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
