"""
Personalized Revenue Optimizer — FastAPI Application

Endpoints:
  POST /score           → Score a single customer
  POST /score/batch     → Score multiple customers
  POST /train           → Retrain all models
  GET  /health          → Health check + model status
  GET  /campaigns       → List available campaign types
  GET  /models/metrics  → View latest training metrics
"""
from __future__ import annotations

import time
import traceback
from contextlib import asynccontextmanager
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware

from app.utils.config import API_TITLE, API_VERSION, CAMPAIGN_CATALOGUE
from app.schemas.schemas import (
    CustomerFeatures,
    BatchScoringRequest,
    BatchScoringResponse,
    CustomerDecision,
    TrainingResult,
    HealthResponse,
)
from app.models.score import models_available, invalidate_model_cache
from app.services.decision_engine import decide


# ── Lifespan ────────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Warm up model cache on startup
    status = models_available()
    loaded = [k for k, v in status.items() if v]
    print(f"[Startup] Models available: {loaded}")
    yield
    print("[Shutdown] Cleaning up.")


# ── App ─────────────────────────────────────────────────────────────────────────

app = FastAPI(
    title=API_TITLE,
    version=API_VERSION,
    description="ML-powered personalized offer recommendation engine.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Health ───────────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check():
    status = models_available()
    all_ok = all(status.values())
    return HealthResponse(
        status="healthy" if all_ok else "degraded",
        models_loaded=status,
        version=API_VERSION,
    )


# ── Scoring ──────────────────────────────────────────────────────────────────────

@app.post("/score", response_model=CustomerDecision, tags=["Scoring"])
def score_single(customer: CustomerFeatures):
    """Score a single customer and return an offer recommendation."""
    df = pd.DataFrame([customer.model_dump()])
    try:
        decisions = decide(df)
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Scoring error: {traceback.format_exc()}")
    return decisions[0]


@app.post("/score/batch", response_model=BatchScoringResponse, tags=["Scoring"])
def score_batch(request: BatchScoringRequest):
    """Score multiple customers in a single call."""
    if not request.customers:
        raise HTTPException(status_code=422, detail="No customers provided.")
    if len(request.customers) > 5000:
        raise HTTPException(status_code=413, detail="Batch size exceeds 5000 customers.")

    df = pd.DataFrame([c.model_dump() for c in request.customers])
    try:
        t0 = time.perf_counter()
        decisions = decide(df)
        elapsed = time.perf_counter() - t0
        print(f"[Batch] Scored {len(decisions)} customers in {elapsed:.2f}s")
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch scoring error: {traceback.format_exc()}")

    high_churn = sum(1 for d in decisions if d.risk_tier == "high_churn")
    high_propensity = sum(1 for d in decisions if d.scores.propensity_score >= 0.6)

    return BatchScoringResponse(
        results=decisions,
        total_customers=len(decisions),
        high_churn_count=high_churn,
        high_propensity_count=high_propensity,
    )


# ── Training ─────────────────────────────────────────────────────────────────────

def _run_full_training() -> list[dict]:
    """Sequentially train all three models."""
    from app.models.train_propensity import train_propensity_model
    from app.models.train_churn import train_churn_model
    from app.models.train_uplift_proxy import train_uplift_model

    results = []
    results.append(train_propensity_model())
    results.append(train_churn_model())
    results.append(train_uplift_model())
    invalidate_model_cache()
    return results


@app.post("/train", response_model=list[TrainingResult], tags=["Training"])
def train_models(background_tasks: BackgroundTasks):
    """
    Retrain all models synchronously.

    For large datasets, consider moving to a background task queue.
    """
    try:
        results = _run_full_training()
        return [TrainingResult(**r) for r in results]
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Training failed: {traceback.format_exc()}")


# ── Catalogue ────────────────────────────────────────────────────────────────────

@app.get("/campaigns", tags=["Reference"])
def list_campaigns() -> dict[str, Any]:
    """Return the full campaign catalogue."""
    return {"campaigns": CAMPAIGN_CATALOGUE}


# ── Model metrics ────────────────────────────────────────────────────────────────

@app.get("/models/metrics", tags=["Reference"])
def model_metrics() -> dict[str, Any]:
    """Return metrics and feature importances from latest training run."""
    import joblib
    from app.utils.config import PROPENSITY_MODEL_PATH, CHURN_MODEL_PATH, UPLIFT_MODEL_PATH

    metrics = {}
    for name, path in [
        ("propensity", PROPENSITY_MODEL_PATH),
        ("churn", CHURN_MODEL_PATH),
        ("uplift", UPLIFT_MODEL_PATH),
    ]:
        if path.exists():
            artifact = joblib.load(path)
            metrics[name] = artifact.get("metrics", {})
        else:
            metrics[name] = {"status": "not trained"}

    return metrics


if __name__ == "__main__":
    import uvicorn
    from app.utils.config import API_HOST, API_PORT
    uvicorn.run("app.api.main:app", host=API_HOST, port=API_PORT, reload=True)
