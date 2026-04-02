"""
Model scoring utilities — loads trained artifacts and runs inference.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import joblib
from functools import lru_cache

from app.utils.config import PROPENSITY_MODEL_PATH, CHURN_MODEL_PATH, UPLIFT_MODEL_PATH
from app.services.feature_builder import engineer_features, load_preprocessor


@lru_cache(maxsize=1)
def _load_propensity_artifact() -> dict:
    if not PROPENSITY_MODEL_PATH.exists():
        raise FileNotFoundError("Propensity model not found. Run: python -m app.models.train_propensity")
    return joblib.load(PROPENSITY_MODEL_PATH)


@lru_cache(maxsize=1)
def _load_churn_artifact() -> dict:
    if not CHURN_MODEL_PATH.exists():
        raise FileNotFoundError("Churn model not found. Run: python -m app.models.train_churn")
    return joblib.load(CHURN_MODEL_PATH)


@lru_cache(maxsize=1)
def _load_uplift_artifact() -> dict:
    if not UPLIFT_MODEL_PATH.exists():
        raise FileNotFoundError("Uplift model not found. Run: python -m app.models.train_uplift_proxy")
    return joblib.load(UPLIFT_MODEL_PATH)


def models_available() -> dict[str, bool]:
    return {
        "propensity": PROPENSITY_MODEL_PATH.exists(),
        "churn":      CHURN_MODEL_PATH.exists(),
        "uplift":     UPLIFT_MODEL_PATH.exists(),
    }


def _preprocess(df: pd.DataFrame) -> np.ndarray:
    preprocessor = load_preprocessor()
    df_eng       = engineer_features(df)
    return preprocessor.transform(df_eng)


def score_propensity(df: pd.DataFrame) -> np.ndarray:
    artifact = _load_propensity_artifact()
    X        = _preprocess(df)
    return artifact["model"].predict_proba(X)[:, 1]


def score_churn(df: pd.DataFrame) -> np.ndarray:
    artifact = _load_churn_artifact()
    X        = _preprocess(df)
    return artifact["model"].predict_proba(X)[:, 1]


def score_uplift(df: pd.DataFrame) -> np.ndarray:
    artifact = _load_uplift_artifact()
    X        = _preprocess(df)
    t1       = artifact["t1_model"].predict_proba(X)[:, 1]
    t0       = artifact["t0_model"].predict_proba(X)[:, 1]
    return t1 - t0


def score_all(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame()
    if "customer_id" in df.columns:
        out["customer_id"] = df["customer_id"].values
    out["propensity_score"] = score_propensity(df)
    out["churn_score"]      = score_churn(df)
    out["uplift_score"]     = score_uplift(df)
    return out


def get_model_feature_importances() -> dict:
    result = {}
    for name, loader in [
        ("propensity", _load_propensity_artifact),
        ("churn",      _load_churn_artifact),
        ("uplift",     _load_uplift_artifact),
    ]:
        try:
            result[name] = loader().get("feature_importances", {})
        except Exception:
            result[name] = {}
    return result


def invalidate_model_cache():
    _load_propensity_artifact.cache_clear()
    _load_churn_artifact.cache_clear()
    _load_uplift_artifact.cache_clear()
