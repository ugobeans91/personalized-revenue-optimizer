"""Feature engineering pipeline for the Revenue Optimizer."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
import joblib
from pathlib import Path

from app.utils.config import NUMERIC_FEATURES, CATEGORICAL_FEATURES, ARTIFACTS_DIR

PREPROCESSOR_PATH = ARTIFACTS_DIR / "preprocessor.pkl"

# Extended numeric features after engineering
_ENG_NUMERIC = NUMERIC_FEATURES + [
    "spend_per_month", "rfm_score", "support_stress",
    "product_penetration", "clv_per_month",
]
_ENG_CAT = CATEGORICAL_FEATURES + ["nps_bucket"]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["spend_per_month"]     = df["monthly_spend"] / (df["tenure_months"].clip(lower=1))
    df["rfm_score"]           = (
        (1 / (df["days_since_last_purchase"].clip(lower=1))) * 30
        + df["login_frequency_30d"]
        + df["monthly_spend"] / 50
    )
    df["nps_bucket"]          = pd.cut(
        df["nps_score"], bins=[-1, 6, 8, 10],
        labels=["detractor", "passive", "promoter"],
    ).astype(str)
    df["support_stress"]      = (df["support_calls_90d"] > 3).astype(int)
    df["product_penetration"] = df["products_owned"] / 7.0
    df["clv_per_month"]       = df["customer_lifetime_value"] / (df["tenure_months"].clip(lower=1))
    return df


def _build_column_transformer() -> ColumnTransformer:
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
    ])
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, _ENG_NUMERIC),
            ("cat", cat_pipe, _ENG_CAT),
        ],
        remainder="drop",
    )


def get_feature_matrix(df: pd.DataFrame, preprocessor=None):
    df_eng = engineer_features(df)
    if preprocessor is None:
        preprocessor = _build_column_transformer()
        X = preprocessor.fit_transform(df_eng)
    else:
        X = preprocessor.transform(df_eng)
    return X, preprocessor


def get_feature_names(preprocessor: ColumnTransformer) -> list:
    return _ENG_NUMERIC + _ENG_CAT


def save_preprocessor(preprocessor: ColumnTransformer) -> None:
    joblib.dump(preprocessor, PREPROCESSOR_PATH)


def load_preprocessor() -> ColumnTransformer:
    if not PREPROCESSOR_PATH.exists():
        raise FileNotFoundError("Preprocessor not found. Run training scripts first.")
    return joblib.load(PREPROCESSOR_PATH)


def customer_dict_to_df(d: dict) -> pd.DataFrame:
    return pd.DataFrame([d])
