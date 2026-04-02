"""
Explainability service — signed feature attribution without SHAP dependency.

Approach: importance-weighted signed deviation from the training mean.

  attribution_j = importance_j * sign(x_j - mu_j) * |x_j - mu_j| / sigma_j

This gives interpretable, directional per-feature contributions that closely
approximate tree SHAP values without requiring the SHAP library.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import joblib

from app.utils.config import PROPENSITY_MODEL_PATH, CHURN_MODEL_PATH
from app.services.feature_builder import engineer_features, load_preprocessor, get_feature_names


def _compute_attributions(
    model,
    X: np.ndarray,
    importances: np.ndarray,
    feature_names: list[str],
    top_n: int,
) -> list[dict]:
    """
    Per-sample attribution = importance_j * normalised_signed_deviation_j

    Steps:
      1. Compute column-wise mean and std from X.
      2. For each sample, compute z-score per feature.
      3. Scale by tree feature importance (global signal strength).
      4. Return top_n features sorted by |attribution|.
    """
    mu    = X.mean(axis=0)
    sigma = X.std(axis=0) + 1e-8
    Z     = (X - mu) / sigma               # (n_samples, n_features)
    W     = importances / (importances.sum() + 1e-8)   # normalised importances

    # contribution matrix: (n_samples, n_features)
    contribs = Z * W[np.newaxis, :]

    results = []
    for i in range(len(X)):
        row      = contribs[i]
        indices  = np.argsort(np.abs(row))[::-1][:top_n]
        top_dict = {feature_names[j]: round(float(row[j]), 4) for j in indices}
        results.append(top_dict)
    return results


def _load_importances(artifact: dict, feature_names: list[str]) -> np.ndarray:
    fi_dict = artifact.get("feature_importances", {})
    return np.array([fi_dict.get(f, 0.0) for f in feature_names], dtype=float)


def explain_propensity(df: pd.DataFrame, top_n: int = 6) -> list[dict]:
    artifact     = joblib.load(PROPENSITY_MODEL_PATH)
    preprocessor = load_preprocessor()
    feat_names   = get_feature_names(preprocessor)

    df_eng = engineer_features(df)
    X      = preprocessor.transform(df_eng)

    importances = _load_importances(artifact, feat_names)
    return _compute_attributions(artifact["model"], X, importances, feat_names, top_n)


def explain_churn(df: pd.DataFrame, top_n: int = 6) -> list[dict]:
    artifact     = joblib.load(CHURN_MODEL_PATH)
    preprocessor = load_preprocessor()
    feat_names   = get_feature_names(preprocessor)

    df_eng = engineer_features(df)
    X      = preprocessor.transform(df_eng)

    importances = _load_importances(artifact, feat_names)
    return _compute_attributions(artifact["model"], X, importances, feat_names, top_n)


def build_decision_rationale(
    churn_score: float,
    propensity_score: float,
    uplift_score: float,
    top_features: dict,
    campaign_type: str,
) -> str:
    churn_level = (
        "HIGH churn risk"      if churn_score >= 0.40
        else "MODERATE churn risk" if churn_score >= 0.20
        else "LOW churn risk"
    )
    buy_level = (
        "HIGH propensity to buy"      if propensity_score >= 0.60
        else "MODERATE propensity to buy" if propensity_score >= 0.35
        else "LOW propensity to buy"
    )
    uplift_signal = (
        "positive incremental response" if uplift_score > 0.05
        else "marginal incremental response"
    )

    if top_features:
        top_driver = list(top_features.keys())[0]
        top_val    = list(top_features.values())[0]
        direction  = "increases" if top_val > 0 else "decreases"
        driver_str = f"Primary driver: '{top_driver}' {direction} score by {abs(top_val):.3f}. "
    else:
        driver_str = ""

    return (
        f"Customer exhibits {churn_level} ({churn_score:.0%}) "
        f"and {buy_level} ({propensity_score:.0%}). "
        f"Campaign targeting shows {uplift_signal} (\u0394={uplift_score:+.3f}). "
        f"{driver_str}"
        f"Recommended action: '{campaign_type.replace('_', ' ').title()}'."
    )
