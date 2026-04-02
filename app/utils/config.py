"""Central configuration for the Personalized Revenue Optimizer."""
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
ARTIFACTS_DIR = ROOT_DIR / "app" / "models" / "artifacts"

ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

# ── Data files ──────────────────────────────────────────────────────────────────
CUSTOMERS_CSV = DATA_DIR / "sample_customers.csv"
CAMPAIGNS_CSV = DATA_DIR / "historical_campaigns.csv"

# ── Model artifact paths ────────────────────────────────────────────────────────
PROPENSITY_MODEL_PATH = ARTIFACTS_DIR / "propensity_model.pkl"
UPLIFT_MODEL_PATH = ARTIFACTS_DIR / "uplift_model.pkl"
CHURN_MODEL_PATH = ARTIFACTS_DIR / "churn_model.pkl"

# ── Feature columns ─────────────────────────────────────────────────────────────
NUMERIC_FEATURES = [
    "age",
    "tenure_months",
    "monthly_spend",
    "login_frequency_30d",
    "support_calls_90d",
    "products_owned",
    "nps_score",
    "days_since_last_purchase",
    "customer_lifetime_value",
]

CATEGORICAL_FEATURES = [
    "segment",
    "preferred_channel",
]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# ── Decision engine thresholds ──────────────────────────────────────────────────
CHURN_RISK_HIGH = 0.40
CHURN_RISK_MEDIUM = 0.20

PROPENSITY_HIGH = 0.60
PROPENSITY_MEDIUM = 0.35

UPLIFT_POSITIVE = 0.05

# ── Campaign offer catalogue ────────────────────────────────────────────────────
CAMPAIGN_CATALOGUE = {
    "upsell_premium": {
        "label": "Upgrade to Premium",
        "description": "Unlock premium features with an exclusive upgrade offer.",
        "offer_values": [10, 15, 20],
        "best_channels": ["email", "in_app"],
    },
    "cross_sell_addon": {
        "label": "Add-on Bundle",
        "description": "Complement your current plan with a tailored add-on bundle.",
        "offer_values": [5, 10, 15],
        "best_channels": ["in_app", "push"],
    },
    "retention_discount": {
        "label": "Loyalty Discount",
        "description": "Special retention offer – stay and save.",
        "offer_values": [15, 20, 25, 30],
        "best_channels": ["email", "sms"],
    },
    "loyalty_reward": {
        "label": "Loyalty Reward",
        "description": "Thank you reward for being a valued customer.",
        "offer_values": [10, 15],
        "best_channels": ["in_app", "push"],
    },
    "reactivation": {
        "label": "Come Back Offer",
        "description": "We miss you! Here's an exclusive offer to welcome you back.",
        "offer_values": [20, 25, 30, 50],
        "best_channels": ["email", "sms"],
    },
}

# ── API settings ────────────────────────────────────────────────────────────────
API_HOST = "0.0.0.0"
API_PORT = 8000
API_TITLE = "Personalized Revenue Optimizer API"
API_VERSION = "1.0.0"
