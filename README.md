# 💰 Personalized Revenue Optimizer

An end-to-end ML system that combines **propensity modeling**, **churn prediction**, and **uplift modeling** to recommend the optimal offer for each customer — maximizing revenue while minimizing churn.

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    Personalized Revenue Optimizer            │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  ┌──────────────┐    ┌───────────────┐    ┌─────────────┐  │
│  │  Propensity  │    │    Churn      │    │   Uplift    │  │
│  │   Model      │    │    Model      │    │   Model     │  │
│  │  (XGBoost)   │    │  (LightGBM)   │    │ (T-Learner) │  │
│  └──────┬───────┘    └──────┬────────┘    └──────┬──────┘  │
│         │                  │                     │         │
│         └──────────────────┴─────────────────────┘         │
│                            │                               │
│                    ┌───────▼────────┐                      │
│                    │ Decision Engine │                      │
│                    │ (Business Rules)│                      │
│                    └───────┬────────┘                      │
│                            │                               │
│               ┌────────────┴──────────────┐               │
│               │                           │               │
│        ┌──────▼──────┐           ┌────────▼──────┐        │
│        │  FastAPI    │           │  Streamlit UI  │        │
│        │  REST API   │           │   Dashboard    │        │
│        └─────────────┘           └───────────────┘        │
└─────────────────────────────────────────────────────────────┘
```

---

## 📁 Project Structure

```
personalized-revenue-optimization/
│
├── app/
│   ├── api/
│   │   └── main.py               # FastAPI application
│   ├── ui/
│   │   └── streamlit_app.py      # Streamlit dashboard
│   ├── models/
│   │   ├── train_propensity.py   # XGBoost propensity model
│   │   ├── train_uplift_proxy.py # T-Learner uplift model
│   │   ├── train_churn.py        # LightGBM churn model
│   │   ├── score.py              # Unified scoring interface
│   │   └── artifacts/            # Serialized model files (.pkl)
│   ├── services/
│   │   ├── decision_engine.py    # Core offer selection logic
│   │   ├── explainability.py     # SHAP-based explanations
│   │   └── feature_builder.py   # Feature engineering pipeline
│   ├── schemas/
│   │   └── schemas.py            # Pydantic request/response models
│   └── utils/
│       └── config.py             # Central configuration
│
├── data/
│   ├── sample_customers.csv      # 2,000 synthetic customers
│   ├── historical_campaigns.csv  # 5,000 historical interactions
│   └── generate_data.py          # Data generation script
│
├── notebooks/
│   └── eda_and_modeling.ipynb    # EDA + model walkthrough
│
├── tests/
│   └── test_decision_engine.py   # pytest test suite
│
├── requirements.txt
├── Dockerfile
└── README.md
```

---

## 🚀 Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Generate synthetic data

```bash
python data/generate_data.py
```

### 3. Train all models

```bash
python -m app.models.train_propensity
python -m app.models.train_churn
python -m app.models.train_uplift_proxy
```

### 4. Start the API

```bash
uvicorn app.api.main:app --host 0.0.0.0 --port 8000 --reload
```

API docs available at: `http://localhost:8000/docs`

### 5. Launch the Streamlit dashboard

```bash
streamlit run app/ui/streamlit_app.py
```

Dashboard available at: `http://localhost:8501`

### 6. Run tests

```bash
pytest tests/ -v
```

---

## 🐳 Docker

Build and run everything in Docker:

```bash
# Build image (trains models automatically)
docker build -t revenue-optimizer .

# Run API
docker run -p 8000:8000 revenue-optimizer

# Run Streamlit UI
docker run -p 8501:8501 revenue-optimizer \
  streamlit run app/ui/streamlit_app.py --server.address 0.0.0.0
```

---

## 🧠 ML Models

### Propensity Model (XGBoost)
- **Target**: `will_buy` (binary)
- **Algorithm**: XGBoost with class imbalance correction
- **Metric**: ROC-AUC, PR-AUC
- **Output**: P(customer purchases next product)

### Churn Model (LightGBM)
- **Target**: `will_churn` (binary)
- **Algorithm**: LightGBM with balanced class weights
- **Metric**: ROC-AUC, PR-AUC
- **Output**: P(customer churns within 90 days)

### Uplift Model (T-Learner)
- **Approach**: Two-Model (T-Learner) causal inference
- **T1 model**: P(respond | treatment=1, X)
- **T0 model**: P(respond | treatment=0, X)
- **Uplift**: T1(X) − T0(X)
- **Metric**: Qini correlation

---

## 🎯 Decision Engine

Business rule priority (highest to lowest):

| Priority | Condition | Campaign |
|----------|-----------|----------|
| 1 | Churn risk ≥ 40% | Retention Discount |
| 2 | Propensity ≥ 60% + Uplift > 5% | Upsell Premium / Cross-sell Add-on |
| 3 | Days since purchase > 90 | Reactivation |
| 4 | Churn risk ≥ 20% | Loyalty Reward |
| 5 | Default | Cross-sell Add-on |

---

## 📡 API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Model status + system health |
| `POST` | `/score` | Score single customer |
| `POST` | `/score/batch` | Score up to 5,000 customers |
| `POST` | `/train` | Retrain all models |
| `GET` | `/campaigns` | Campaign catalogue |
| `GET` | `/models/metrics` | Training metrics |

### Example: Score a customer

```bash
curl -X POST http://localhost:8000/score \
  -H "Content-Type: application/json" \
  -d '{
    "customer_id": "CUST00001",
    "age": 38,
    "tenure_months": 24,
    "monthly_spend": 145.0,
    "login_frequency_30d": 12,
    "support_calls_90d": 2,
    "products_owned": 3,
    "nps_score": 8,
    "segment": "gold",
    "preferred_channel": "email",
    "days_since_last_purchase": 14,
    "customer_lifetime_value": 3480.0
  }'
```

---

## 🔍 Explainability

Every prediction includes SHAP-based feature attributions:

```json
{
  "explainability": {
    "top_features": {
      "monthly_spend": 0.142,
      "rfm_score": 0.098,
      "tenure_months": -0.061,
      "nps_score": 0.055
    },
    "decision_rationale": "Customer exhibits LOW churn risk (12%) and HIGH propensity to buy (73%). Campaign targeting shows positive incremental response (Δ=+0.082). Primary driver: 'monthly_spend' increases the score by 0.142. Recommended action: 'Upsell Premium'."
  }
}
```

---

## ⚙️ Configuration

All thresholds and paths live in `app/utils/config.py`:

```python
CHURN_RISK_HIGH   = 0.40  # route to retention campaign
CHURN_RISK_MEDIUM = 0.20  # route to loyalty reward
PROPENSITY_HIGH   = 0.60  # high confidence buy signal
PROPENSITY_MEDIUM = 0.35  # moderate buy signal
UPLIFT_POSITIVE   = 0.05  # minimum meaningful uplift
```

---

## 🧪 Testing

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ -v --cov=app --cov-report=html
```

Test coverage includes:
- Churn/value tier logic
- Campaign selection rules (all 6 paths)
- Revenue lift estimation
- Confidence label logic
- Pydantic schema validation (segment, channel, NPS bounds)

---

## 📈 Feature Engineering

Derived features added on top of raw inputs:

| Feature | Description |
|---------|-------------|
| `spend_per_month` | Monthly spend ÷ tenure |
| `rfm_score` | Composite recency-frequency-monetary index |
| `nps_bucket` | Detractor / Passive / Promoter |
| `support_stress` | Flag: support calls > 3 in 90 days |
| `product_penetration` | Products owned ÷ catalogue size |
| `clv_per_month` | CLV ÷ tenure |
