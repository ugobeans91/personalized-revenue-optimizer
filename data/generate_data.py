"""Script to generate synthetic sample data for the revenue optimizer."""
import numpy as np
import pandas as pd

np.random.seed(42)
N = 2000

# === sample_customers.csv ===
ages = np.random.randint(18, 75, N)
tenures = np.random.randint(0, 120, N)
monthly_spend = np.clip(np.random.exponential(120, N), 10, 1000).round(2)
login_freq = np.random.poisson(8, N)
support_calls = np.random.poisson(1.5, N)
products_owned = np.random.randint(1, 8, N)
nps_score = np.random.randint(0, 11, N)
segments = np.random.choice(["bronze", "silver", "gold", "platinum"], N, p=[0.4, 0.35, 0.2, 0.05])
channels = np.random.choice(["email", "push", "sms", "in_app"], N)
last_purchase_days = np.random.randint(0, 365, N)
clv = (monthly_spend * tenures * np.random.uniform(0.5, 2.0, N)).round(2)

# Propensity label: prob to buy next product
buy_prob = (
    0.05
    + 0.003 * monthly_spend / 100
    + 0.002 * products_owned
    + 0.001 * login_freq
    - 0.001 * last_purchase_days / 30
    + 0.01 * (segments == "gold").astype(int)
    + 0.02 * (segments == "platinum").astype(int)
)
buy_prob = np.clip(buy_prob, 0.02, 0.95)
will_buy = np.random.binomial(1, buy_prob)

# Churn label
churn_prob = (
    0.05
    + 0.002 * support_calls
    - 0.001 * login_freq
    - 0.0005 * tenures
    + 0.002 * last_purchase_days / 30
    - 0.005 * (nps_score >= 8).astype(int)
    + 0.01 * (segments == "bronze").astype(int)
)
churn_prob = np.clip(churn_prob, 0.01, 0.85)
will_churn = np.random.binomial(1, churn_prob)

customer_ids = [f"CUST{str(i).zfill(5)}" for i in range(1, N + 1)]

customers_df = pd.DataFrame({
    "customer_id": customer_ids,
    "age": ages,
    "tenure_months": tenures,
    "monthly_spend": monthly_spend,
    "login_frequency_30d": login_freq,
    "support_calls_90d": support_calls,
    "products_owned": products_owned,
    "nps_score": nps_score,
    "segment": segments,
    "preferred_channel": channels,
    "days_since_last_purchase": last_purchase_days,
    "customer_lifetime_value": clv,
    "will_buy": will_buy,
    "will_churn": will_churn,
})

customers_df.to_csv("/home/claude/personalized-revenue-optimization/data/sample_customers.csv", index=False)
print(f"Saved sample_customers.csv with {N} rows")

# === historical_campaigns.csv ===
M = 5000
campaign_types = np.random.choice(
    ["upsell_premium", "cross_sell_addon", "retention_discount", "loyalty_reward", "reactivation"],
    M,
)
campaign_channels = np.random.choice(["email", "push", "sms", "in_app"], M)
offer_values = np.random.choice([5, 10, 15, 20, 25, 30, 50], M)
cust_ids_hist = np.random.choice(customer_ids, M)

# Response depends on campaign + channel interaction
base_response = 0.1
channel_bonus = {"email": 0.05, "push": 0.07, "sms": 0.06, "in_app": 0.09}
type_bonus = {
    "upsell_premium": 0.04,
    "cross_sell_addon": 0.05,
    "retention_discount": 0.08,
    "loyalty_reward": 0.06,
    "reactivation": 0.03,
}
responded = np.array([
    np.random.binomial(
        1,
        np.clip(
            base_response
            + channel_bonus[campaign_channels[i]]
            + type_bonus[campaign_types[i]]
            + offer_values[i] * 0.002
            + np.random.normal(0, 0.02),
            0.01, 0.95,
        ),
    )
    for i in range(M)
])
revenue_generated = (responded * offer_values * np.random.uniform(2, 8, M)).round(2)

campaigns_df = pd.DataFrame({
    "campaign_id": [f"CAMP{str(i).zfill(6)}" for i in range(1, M + 1)],
    "customer_id": cust_ids_hist,
    "campaign_type": campaign_types,
    "channel": campaign_channels,
    "offer_value": offer_values,
    "responded": responded,
    "revenue_generated": revenue_generated,
    "sent_at": pd.date_range("2023-01-01", periods=M, freq="2h"),
})

campaigns_df.to_csv("/home/claude/personalized-revenue-optimization/data/historical_campaigns.csv", index=False)
print(f"Saved historical_campaigns.csv with {M} rows")
