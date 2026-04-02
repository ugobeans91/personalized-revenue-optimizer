# ── Build stage ──────────────────────────────────────────────────────────────────
FROM python:3.11-slim AS base

RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc g++ libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python deps (sklearn-only, no XGBoost/LightGBM/SHAP required)
COPY requirements.txt .
RUN pip install --no-cache-dir \
        scikit-learn numpy pandas joblib scipy \
        matplotlib seaborn plotly \
        fastapi "uvicorn[standard]" python-multipart \
        streamlit \
        pytest

# Copy application source
COPY . .

# Create artifacts directory
RUN mkdir -p app/models/artifacts

# ── Training stage (bakes trained models into the image) ─────────────────────────
RUN python data/generate_data.py \
 && python -m app.models.train_propensity \
 && python -m app.models.train_churn \
 && python -m app.models.train_uplift_proxy \
 && echo "Training complete."

# ── Runtime ──────────────────────────────────────────────────────────────────────
EXPOSE 8000 8501

# Health check — pings the API
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s \
  CMD curl -f http://localhost:8000/health || exit 1

# Default: REST API. Override CMD for Streamlit:
#   docker run -p 8501:8501 revenue-optimizer \
#     streamlit run app/ui/streamlit_app.py --server.address 0.0.0.0
CMD ["uvicorn", "app.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
