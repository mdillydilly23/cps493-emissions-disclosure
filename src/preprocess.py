from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    CLASSIFICATION_TARGET,
    COMPANY_COL,
    DATE_COL,
    DISCLOSURE_DROP_COLS,
    FEATURE_SET_DISCLOSURE,
    FEATURE_SETS,
    HIGH_EMITTER_TRAIN_QUANTILE,
    ID_COLS,
    LEAKAGE_COLS,
    RANDOM_STATE,
    REGRESSION_TARGET,
    TEST_COMPANY_FRACTION,
)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    out = df.dropna(subset=[COMPANY_COL]).copy()
    if REGRESSION_TARGET not in out.columns:
        raise ValueError(
            f"Expected column {REGRESSION_TARGET!r}. "
            "Download carbon_emission_dataset_with_Industry.csv from Kaggle "
            "and save as data/raw/carbon_emission.csv"
        )

    if DATE_COL in out.columns:
        out[DATE_COL] = pd.to_datetime(out[DATE_COL], errors="coerce")
        out["Year"] = out[DATE_COL].dt.year
        out["Month"] = out[DATE_COL].dt.month

    for col in out.columns:
        if col == DATE_COL or pd.api.types.is_numeric_dtype(out[col]):
            continue
        out[col] = out[col].fillna("Unknown").astype(str)

    return out


def high_emitter_threshold(
    reference: pd.Series, quantile: float = HIGH_EMITTER_TRAIN_QUANTILE
) -> float:
    return float(reference.quantile(quantile))


def apply_high_emitter_labels(df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    out = df.copy()
    out[CLASSIFICATION_TARGET] = (out[REGRESSION_TARGET] > threshold).astype(int)
    return out


def add_high_emitter_labels(
    train_df: pd.DataFrame, test_df: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Label both splits with a threshold computed from the training split only."""
    threshold = high_emitter_threshold(train_df[REGRESSION_TARGET])
    return (
        apply_high_emitter_labels(train_df, threshold),
        apply_high_emitter_labels(test_df, threshold),
    )


def feature_columns(df: pd.DataFrame, feature_set: str) -> list[str]:
    """Columns allowed as model inputs. The single place where columns are excluded."""
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"Unknown feature set {feature_set!r}; expected one of {FEATURE_SETS}.")
    drop = {*ID_COLS, *LEAKAGE_COLS}
    if feature_set == FEATURE_SET_DISCLOSURE:
        drop.update(DISCLOSURE_DROP_COLS)
    return [c for c in df.columns if c not in drop]


def split_feature_types(df: pd.DataFrame, columns: list[str]) -> tuple[list[str], list[str]]:
    numeric = [c for c in columns if pd.api.types.is_numeric_dtype(df[c])]
    categorical = [c for c in columns if c not in numeric]
    return numeric, categorical


def build_xy(
    df: pd.DataFrame, target: str, feature_set: str
) -> tuple[pd.DataFrame, np.ndarray]:
    return df[feature_columns(df, feature_set)], df[target].to_numpy()


def company_train_test_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out whole companies so test rows never share a company with training rows."""
    n_companies = df[COMPANY_COL].nunique()
    if n_companies < 5:
        warnings.warn(
            f"Only {n_companies} companies: falling back to a random row split, "
            "so test rows share companies with training rows.",
            stacklevel=2,
        )
        return train_test_split(
            df, test_size=TEST_COMPANY_FRACTION, random_state=RANDOM_STATE
        )

    splitter = GroupShuffleSplit(
        n_splits=1, test_size=TEST_COMPANY_FRACTION, random_state=RANDOM_STATE
    )
    idx_train, idx_test = next(splitter.split(df, groups=df[COMPANY_COL]))
    return df.iloc[idx_train], df.iloc[idx_test]


def make_preprocessor(
    numeric_features: list[str], categorical_features: list[str]
) -> ColumnTransformer:
    transformers = []
    if numeric_features:
        transformers.append(
            (
                "num",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]
                ),
                numeric_features,
            )
        )
    if categorical_features:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        (
                            "onehot",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                        ),
                    ]
                ),
                categorical_features,
            )
        )
    if not transformers:
        raise ValueError("No feature columns available for modeling.")
    return ColumnTransformer(transformers=transformers)


def make_model_pipeline(df: pd.DataFrame, feature_set: str, estimator) -> Pipeline:
    """Preprocessing + estimator; everything is fit on training data only."""
    numeric, categorical = split_feature_types(df, feature_columns(df, feature_set))
    return Pipeline(
        [("prep", make_preprocessor(numeric, categorical)), ("model", estimator)]
    )
