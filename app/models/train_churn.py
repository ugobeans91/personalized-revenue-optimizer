"""
Train churn prediction model.

Algorithm: GradientBoostingClassifier (sklearn).

Usage:
    python -m app.models.train_churn
"""
from __future__ import annotations
import json, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.utils.class_weight import compute_sample_weight
import joblib

from app.utils.config import CUSTOMERS_CSV, CHURN_MODEL_PATH
from app.services.feature_builder import get_feature_matrix, get_feature_names, load_preprocessor, engineer_features


def train_churn_model() -> dict:
    print("=" * 60)
    print("  CHURN MODEL TRAINING  (GradientBoostingClassifier)")
    print("=" * 60)

    df = pd.read_csv(CUSTOMERS_CSV)
    print(f"Loaded {len(df)} customers")

    try:
        preprocessor = load_preprocessor()
        df_eng = engineer_features(df)
        X = preprocessor.transform(df_eng)
        print("  Using existing preprocessor.")
    except FileNotFoundError:
        X, preprocessor = get_feature_matrix(df)
        print("  Fitted new preprocessor.")

    y = df["will_churn"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    sw = compute_sample_weight("balanced", y_train)

    model = GradientBoostingClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.04,
        subsample=0.8,
        min_samples_leaf=15,
        max_features="sqrt",
        random_state=42,
        verbose=0,
    )

    print("Training GradientBoostingClassifier ...")
    model.fit(X_train, y_train, sample_weight=sw)

    y_proba = model.predict_proba(X_test)[:, 1]
    y_pred  = (y_proba >= 0.5).astype(int)

    roc_auc = roc_auc_score(y_test, y_proba)
    pr_auc  = average_precision_score(y_test, y_proba)
    acc     = accuracy_score(y_test, y_pred)

    print(f"\n  ROC-AUC : {roc_auc:.4f}")
    print(f"  PR-AUC  : {pr_auc:.4f}")
    print(f"  Accuracy: {acc:.4f}")

    feature_names = get_feature_names(preprocessor)
    importances   = dict(zip(feature_names, model.feature_importances_.tolist()))
    top_features  = dict(sorted(importances.items(), key=lambda x: x[1], reverse=True)[:10])
    print(f"  Top features: {list(top_features.keys())[:5]}")

    artifact = {
        "model": model,
        "feature_names": feature_names,
        "metrics": {"roc_auc": roc_auc, "pr_auc": pr_auc, "accuracy": acc},
        "feature_importances": importances,
    }
    joblib.dump(artifact, CHURN_MODEL_PATH)
    print(f"\n  ✓ Saved → {CHURN_MODEL_PATH}")

    return {
        "model_name": "churn_model",
        "roc_auc": round(roc_auc, 4),
        "pr_auc":  round(pr_auc, 4),
        "accuracy": round(acc, 4),
        "feature_importances": top_features,
        "message": "Churn model trained and saved successfully.",
    }


if __name__ == "__main__":
    result = train_churn_model()
    print(json.dumps(result, indent=2))
