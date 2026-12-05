from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    CLASSIFICATION_TARGET,
    COMPANY_COL,
    DISCLOSURE_DROP_COLS,
    FEATURE_SET_DISCLOSURE,
    FEATURE_SETS,
    HIGH_EMITTER_TRAIN_QUANTILE,
    INTENSITY_COL,
    operational_feature_names,
    OPERATIONAL_COL,
    RANDOM_STATE,
    REGRESSION_TARGET,
    REVENUE_COL,
    SECTOR_COL,
    TEST_COMPANY_FRACTION,
    YEAR_COL,
)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    out = df.dropna(subset=[COMPANY_COL]).copy()
    out[COMPANY_COL] = out[COMPANY_COL].astype(str)
    required = [SECTOR_COL, REVENUE_COL, OPERATIONAL_COL, INTENSITY_COL]
    missing = [column for column in required if column not in out.columns]
    if missing:
        raise ValueError(
            f"Expected columns {missing}. "
            "Run python scripts/build_sector_dataset.py to build the company-day file."
        )
    for col in (REVENUE_COL, OPERATIONAL_COL, INTENSITY_COL):
        out[col] = pd.to_numeric(out[col], errors="raise")
        if not (np.isfinite(out[col]) & out[col].gt(0)).all():
            raise ValueError(f"{col} must contain finite, positive values.")
    if YEAR_COL in out.columns:
        out[YEAR_COL] = pd.to_numeric(out[YEAR_COL], errors="coerce").astype(int)

    for col in out.columns:
        if col == COMPANY_COL or pd.api.types.is_numeric_dtype(out[col]):
            continue
        out[col] = out[col].fillna("Unknown").astype(str)
    return out


def high_emitter_threshold(
    reference: pd.Series, quantile: float = HIGH_EMITTER_TRAIN_QUANTILE
) -> float:
    return float(reference.quantile(quantile))


def sector_baselines(reference: pd.DataFrame) -> pd.DataFrame:
    """Per-sector intensity median and high-emitter cut, fit on reference rows only."""
    rows = {}
    for sector, sub in reference.groupby(SECTOR_COL):
        rows[sector] = {
            "median": float(sub[INTENSITY_COL].median()),
            "threshold": high_emitter_threshold(sub[INTENSITY_COL]),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def apply_sector_targets(df: pd.DataFrame, baselines: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    median = out[SECTOR_COL].map(baselines["median"])
    threshold = out[SECTOR_COL].map(baselines["threshold"])
    if median.isna().any() or threshold.isna().any():
        raise ValueError("Every evaluation sector needs an intensity baseline from training.")
    intensity = out[INTENSITY_COL].to_numpy()
    out[REGRESSION_TARGET] = np.log(intensity) - np.log(median.to_numpy())
    out[CLASSIFICATION_TARGET] = (intensity > threshold.to_numpy()).astype(int)
    return out


def add_sector_relative_targets(
    train_df: pd.DataFrame, test_df: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score every company against the training companies in its own sector.

    Test companies do not enter the sector median or the high-emitter cut.
    """
    baselines = sector_baselines(train_df)
    return apply_sector_targets(train_df, baselines), apply_sector_targets(test_df, baselines)


def feature_columns(df: pd.DataFrame, feature_set: str) -> list[str]:
    """Columns allowed as model inputs. The single place where columns are excluded."""
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"Unknown feature set {feature_set!r}; expected one of {FEATURE_SETS}.")
    allowed = set(operational_feature_names()) | {"Intensity_Lag_1y"}
    if feature_set == FEATURE_SET_DISCLOSURE:
        allowed.difference_update(DISCLOSURE_DROP_COLS)
    return [column for column in df.columns if column in allowed]


def split_feature_types(df: pd.DataFrame, columns: list[str]) -> tuple[list[str], list[str]]:
    numeric = [c for c in columns if pd.api.types.is_numeric_dtype(df[c])]
    categorical = [c for c in columns if c not in numeric]
    return numeric, categorical


def build_xy(
    df: pd.DataFrame, target: str, feature_set: str
) -> tuple[pd.DataFrame, np.ndarray]:
    return df[feature_columns(df, feature_set)], df[target].to_numpy()


def company_train_test_split(
    df: pd.DataFrame, fraction: float = TEST_COMPANY_FRACTION, seed: int = RANDOM_STATE
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out whole companies inside each sector.

    A test row never shares a company with a training row, and every sector
    that has at least two companies contributes held-out companies.
    """
    if not 0 < fraction < 1:
        raise ValueError("Holdout fraction must be between zero and one.")
    rng = np.random.default_rng(seed)
    test_ids: list[str] = []
    for _, sub in df.groupby(SECTOR_COL):
        companies = np.array(sorted(sub[COMPANY_COL].unique()))
        if len(companies) < 2:
            continue
        rng.shuffle(companies)
        n_test = int(round(len(companies) * fraction))
        n_test = min(max(n_test, 1), len(companies) - 1)
        test_ids.extend(companies[:n_test].tolist())

    if not test_ids:
        raise ValueError("Holding out a company requires at least two companies in one sector.")

    test_mask = df[COMPANY_COL].isin(set(test_ids))
    return df.loc[~test_mask].copy(), df.loc[test_mask].copy()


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
