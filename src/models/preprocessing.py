"""Phase 4 — model-family-specific, leakage-safe preprocessing.

Implements the recommendations in `reports/phase_3/PREPROCESSING_PLAN.md`
as fittable sklearn transformers. Every transformer here is fit ONLY on
whatever data is passed to `.fit()` -- callers are responsible for passing
only the internal-training split (never validation or held-out test rows)
at fit time. No global statistic (median, scale, percentile, category
list) is ever computed over the full 356,255-row table.

Four preprocessing variants, one per model family:
    - Logistic Regression: median imputation, optional log1p on
      Phase-3-flagged heavily-skewed features, RobustScaler, categorical
      one-hot encoding.
    - Decision Tree / Random Forest: median imputation (sklearn trees
      cannot take NaN), ordinal encoding for categoricals, no scaling, no
      log transform, no capping.
    - XGBoost: native missing-value handling -- no numeric imputation at
      all (NaN passed through), ordinal encoding for categoricals only
      (XGBoost still needs numeric input for categorical columns unless
      the experimental pandas-categorical path is used; ordinal encoding
      is the simplest leakage-safe choice here and preserves the
      near-zero cardinality of these 8 columns).

`Winsorizer` is a separate, optional train-fitted capping transformer used
specifically in the Phase 4 outlier-treatment ablation (Experiment 8) --
it is NOT part of the default Logistic Regression pipeline, so that
ablation variant A ("raw", i.e. no capping) and variant B ("capped") are
clearly distinguishable.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, RobustScaler


class Winsorizer(BaseEstimator, TransformerMixin):
    """Clip each column to [p_low, p_high] percentiles learned at fit time only."""

    def __init__(self, lower_pct: float = 1.0, upper_pct: float = 99.0):
        self.lower_pct = lower_pct
        self.upper_pct = upper_pct

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lower_ = np.nanpercentile(X, self.lower_pct, axis=0)
        self.upper_ = np.nanpercentile(X, self.upper_pct, axis=0)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float).copy()
        return np.clip(X, self.lower_, self.upper_)


def _log1p_safe(X):
    # Applied only to columns confirmed non-negative in Phase 3; clip at 0
    # defensively in case an unseen validation/test row has a small
    # negative value from floating point noise (none are expected).
    X = np.asarray(X, dtype=float)
    return np.log1p(np.clip(X, a_min=0, a_max=None))


def build_logreg_preprocessor(numeric_features, categorical_features, skewed_features,
                               winsorize_features=None):
    """Median impute -> [optional winsorize] -> [optional log1p on skewed cols] -> RobustScaler.

    numeric_features: all 114 numeric columns.
    skewed_features: subset (Phase 3 "KEEP WITH TRANSFORMATION", 18 cols)
        that get log1p in addition to scaling.
    winsorize_features: optional subset (used only in the outlier ablation,
        Experiment 8) that get percentile-capped before any further
        transform -- e.g. ['amt_income_total'].
    """
    winsorize_features = winsorize_features or []
    plain_numeric = [c for c in numeric_features if c not in skewed_features]
    skewed_no_cap = [c for c in skewed_features if c not in winsorize_features]
    skewed_capped = [c for c in skewed_features if c in winsorize_features]
    plain_capped = [c for c in plain_numeric if c in winsorize_features]
    plain_numeric = [c for c in plain_numeric if c not in winsorize_features]

    transformers = []
    if plain_numeric:
        transformers.append((
            "num_plain",
            Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", RobustScaler())]),
            plain_numeric,
        ))
    if plain_capped:
        transformers.append((
            "num_plain_capped",
            Pipeline([
                ("impute", SimpleImputer(strategy="median")),
                ("winsorize", Winsorizer()),
                ("scale", RobustScaler()),
            ]),
            plain_capped,
        ))
    if skewed_no_cap:
        transformers.append((
            "num_skewed_log",
            Pipeline([
                ("impute", SimpleImputer(strategy="median")),
                ("log1p", FunctionTransformer(_log1p_safe, feature_names_out="one-to-one")),
                ("scale", RobustScaler()),
            ]),
            skewed_no_cap,
        ))
    if skewed_capped:
        transformers.append((
            "num_skewed_log_capped",
            Pipeline([
                ("impute", SimpleImputer(strategy="median")),
                ("winsorize", Winsorizer()),
                ("log1p", FunctionTransformer(_log1p_safe, feature_names_out="one-to-one")),
                ("scale", RobustScaler()),
            ]),
            skewed_capped,
        ))
    if categorical_features:
        transformers.append((
            "cat",
            Pipeline([
                ("impute", SimpleImputer(strategy="most_frequent")),
                ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]),
            categorical_features,
        ))
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)


def build_tree_preprocessor(numeric_features, categorical_features):
    """Median impute numeric (sklearn trees need finite values); ordinal-encode categoricals.

    No scaling, no log transform, no winsorization -- per Phase 3
    PREPROCESSING_PLAN.md, trees are invariant to monotonic transforms and
    robust to outliers/skew by construction.
    """
    transformers = [
        ("num", SimpleImputer(strategy="median"), numeric_features),
    ]
    if categorical_features:
        transformers.append((
            "cat",
            Pipeline([
                ("impute", SimpleImputer(strategy="most_frequent")),
                ("ordinal", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
            ]),
            categorical_features,
        ))
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)


def _to_float64(X):
    # DuckDB's .df() yields pandas nullable Int64 for some integer columns
    # with nulls (pandas.NA); XGBoost/numpy need plain float64 NaN instead.
    # This is a dtype coercion only -- no value is imputed, learned, or
    # dropped, and NaN (missingness) is fully preserved for XGBoost's
    # native missing-value handling.
    import pandas as pd
    if hasattr(X, "astype"):
        return X.astype("float64").to_numpy() if hasattr(X, "to_numpy") else X.astype("float64")
    return np.asarray(X, dtype="float64")


def build_xgboost_preprocessor(numeric_features, categorical_features):
    """No numeric imputation (XGBoost handles NaN natively via a learned default
    split direction) -- only categorical columns are encoded, since XGBoost's
    sklearn wrapper still needs numeric input for those. NaN passed through
    unchanged for numeric columns (only a dtype coercion is applied, not an
    imputation).
    """
    transformers = [
        ("num", FunctionTransformer(_to_float64, feature_names_out="one-to-one"), numeric_features),
    ]
    if categorical_features:
        transformers.append((
            "cat",
            Pipeline([
                ("impute", SimpleImputer(strategy="most_frequent")),
                ("ordinal", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
            ]),
            categorical_features,
        ))
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)
