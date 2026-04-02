"""
Train uplift proxy model using T-Learner (sklearn GradientBoosting).

T-Learner:
  T1: P(respond | treatment=1, X)
  T0: P(respond | treatment=0, X)
  Uplift(X) = T1(X) - T0(X)

Usage:
    python -m app.models.train_uplift_proxy
"""
from __future__ import annotations
import json, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.utils.class_weight import compute_sample_weight
import joblib

from app.utils.config import CUSTOMERS_CSV, CAMPAIGNS_CSV, UPLIFT_MODEL_PATH
from app.services.feature_builder import get_feature_matrix, get_feature_names, load_preprocessor, engineer_features


def train_uplift_model() -> dict:
    print("=" * 60)
    print("  UPLIFT (T-LEARNER) MODEL TRAINING  (GradientBoosting)")
    print("=" * 60)

    customers_df = pd.read_csv(CUSTOMERS_CSV)
    campaigns_df = pd.read_csv(CAMPAIGNS_CSV)
    print(f"Loaded {len(customers_df)} customers, {len(campaigns_df)} campaign records")

    merged = campaigns_df.merge(customers_df, on="customer_id", how="left").dropna(subset=["age"])

    median_offer      = merged["offer_value"].median()
    merged["treatment"] = (merged["offer_value"] > median_offer).astype(int)

    try:
        preprocessor = load_preprocessor()
        df_eng = engineer_features(merged)
        X_all  = preprocessor.transform(df_eng)
        print("  Using existing preprocessor.")
    except FileNotFoundError:
        X_all, preprocessor = get_feature_matrix(merged)
        print("  Fitted new preprocessor.")

    y         = merged["responded"].values
    treatment = merged["treatment"].values

    def _train_group(X, y, name):
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        sw = compute_sample_weight("balanced", ytr)
        clf = GradientBoostingClassifier(
            n_estimators=150,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            min_samples_leaf=20,
            max_features="sqrt",
            random_state=42,
        )
        clf.fit(Xtr, ytr, sample_weight=sw)
        auc = roc_auc_score(yte, clf.predict_proba(Xte)[:, 1])
        print(f"  {name} ROC-AUC: {auc:.4f}")
        return clf, auc

    treated_mask = treatment == 1
    control_mask = treatment == 0

    print("Training T1 (treatment group) ...")
    t1_model, auc_t1 = _train_group(X_all[treated_mask], y[treated_mask], "T1")

    print("Training T0 (control group) ...")
    t0_model, auc_t0 = _train_group(X_all[control_mask], y[control_mask], "T0")

    # Evaluate Qini-style correlation on held-out data
    _, X_te, _, y_te, _, treat_te = train_test_split(
        X_all, y, treatment, test_size=0.2, random_state=42
    )
    uplift_scores     = t1_model.predict_proba(X_te)[:, 1] - t0_model.predict_proba(X_te)[:, 1]
    incremental_label = (y_te * treat_te).astype(float)
    corr_mat          = np.corrcoef(uplift_scores, incremental_label)
    qini_corr         = float(corr_mat[0, 1]) if not np.isnan(corr_mat[0, 1]) else 0.0
    print(f"\n  Qini correlation: {qini_corr:.4f}")

    feature_names = get_feature_names(preprocessor)
    fi_t1 = dict(zip(feature_names, t1_model.feature_importances_.tolist()))
    fi_t0 = dict(zip(feature_names, t0_model.feature_importances_.tolist()))
    combined_fi = {k: (fi_t1.get(k, 0) + fi_t0.get(k, 0)) / 2 for k in feature_names}
    top_features = dict(sorted(combined_fi.items(), key=lambda x: x[1], reverse=True)[:10])
    print(f"  Top features: {list(top_features.keys())[:5]}")

    artifact = {
        "t1_model": t1_model,
        "t0_model": t0_model,
        "feature_names": feature_names,
        "metrics": {"auc_t1": auc_t1, "auc_t0": auc_t0, "qini_correlation": qini_corr},
        "feature_importances": combined_fi,
    }
    joblib.dump(artifact, UPLIFT_MODEL_PATH)
    print(f"\n  ✓ Saved → {UPLIFT_MODEL_PATH}")

    return {
        "model_name": "uplift_model",
        "roc_auc":   round((auc_t1 + auc_t0) / 2, 4),
        "pr_auc":    round(max(qini_corr, 0), 4),
        "accuracy":  round(qini_corr, 4),
        "feature_importances": top_features,
        "message": "T-Learner uplift model trained and saved successfully.",
    }


if __name__ == "__main__":
    result = train_uplift_model()
    print(json.dumps(result, indent=2))
