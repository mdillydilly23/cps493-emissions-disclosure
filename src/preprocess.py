from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC

from src.config import (
    ANNUAL_INTENSITY_COL,
    CALENDAR_FEATURES,
    CLASSIFICATION_TARGET,
    COMPANY_COL,
    DATE_COL,
    DISCLOSURE_DROP_COLS,
    FEATURE_SET_DISCLOSURE,
    FEATURE_SETS,
    HIGH_EMITTER_TRAIN_QUANTILE,
    INDUSTRY_COL,
    INTENSITY_COL,
    OPERATIONAL_COL,
    RANDOM_STATE,
    REGRESSION_TARGET,
    REVENUE_COL,
    SECTOR_COL,
    TEST_COMPANY_FRACTION,
    YEAR_COL,
    operational_feature_names,
)
from src.features import add_calendar_features

# Linear models get a full-rank design: Sector is dropped when Industry is present
# (industry determines sector) and one category per categorical is dropped.
LINEAR_ESTIMATORS = (LinearRegression, LogisticRegression, LinearSVC, Lasso, Ridge)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Validate the company-day file and add the company-year intensity and calendar features."""
    required = [COMPANY_COL, SECTOR_COL, YEAR_COL, REVENUE_COL, OPERATIONAL_COL, INTENSITY_COL]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(
            f"Expected columns {missing}. "
            "Run python scripts/build_sector_dataset.py to build the company-day file."
        )
    absent = [column for column in operational_feature_names() if column not in df.columns]
    if absent:
        raise ValueError(
            f"Dataset is missing registered features {absent}. "
            "Rebuild it with python scripts/build_sector_dataset.py."
        )
    out = df.dropna(subset=[COMPANY_COL]).copy()
    out[COMPANY_COL] = out[COMPANY_COL].astype(str)
    for col in (REVENUE_COL, OPERATIONAL_COL, INTENSITY_COL):
        out[col] = pd.to_numeric(out[col], errors="raise")
        if not (np.isfinite(out[col]) & out[col].gt(0)).all():
            raise ValueError(f"{col} must contain finite, positive values.")
    year = pd.to_numeric(out[YEAR_COL], errors="coerce")
    if year.isna().any() or not np.equal(np.mod(year, 1), 0).all():
        raise ValueError(f"{YEAR_COL} must be a whole-number year on every row.")
    out[YEAR_COL] = year.astype(int)

    for col in out.columns:
        if col == COMPANY_COL or pd.api.types.is_numeric_dtype(out[col]):
            continue
        out[col] = out[col].fillna("Unknown").astype(str)

    # Revenue is annual, so the mean of the daily annualized intensities is that
    # year's scope 1 + 2 divided by that year's revenue.
    out[ANNUAL_INTENSITY_COL] = out.groupby([COMPANY_COL, YEAR_COL])[INTENSITY_COL].transform("mean")
    if DATE_COL in out.columns:
        out = add_calendar_features(out)
    return out


def high_emitter_threshold(
    reference: pd.Series, quantile: float = HIGH_EMITTER_TRAIN_QUANTILE
) -> float:
    return float(reference.quantile(quantile))


def sector_baselines(reference: pd.DataFrame) -> pd.DataFrame:
    """Per-sector median and high-emitter cut of company-year intensity, from reference rows only."""
    rows = {}
    # Repeating an annual value for every day changes interpolated quantiles.
    annual = reference.drop_duplicates([COMPANY_COL, YEAR_COL])
    for sector, sub in annual.groupby(SECTOR_COL):
        rows[sector] = {
            "median": float(sub[ANNUAL_INTENSITY_COL].median()),
            "threshold": high_emitter_threshold(sub[ANNUAL_INTENSITY_COL]),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def apply_sector_targets(df: pd.DataFrame, baselines: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    median = out[SECTOR_COL].map(baselines["median"])
    threshold = out[SECTOR_COL].map(baselines["threshold"])
    if median.isna().any() or threshold.isna().any():
        raise ValueError("Every evaluation sector needs an intensity baseline from training.")
    intensity = out[ANNUAL_INTENSITY_COL].to_numpy()
    out[REGRESSION_TARGET] = np.log(intensity) - np.log(median.to_numpy())
    out[CLASSIFICATION_TARGET] = (intensity > threshold.to_numpy()).astype(int)
    return out


def add_sector_relative_targets(
    train_df: pd.DataFrame, test_df: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score every company-year against training company-years in its own sector.

    Test companies do not enter the sector median or the high-emitter cut.
    """
    baselines = sector_baselines(train_df)
    return apply_sector_targets(train_df, baselines), apply_sector_targets(test_df, baselines)


def feature_columns(df: pd.DataFrame, feature_set: str, extra: tuple[str, ...] = ()) -> list[str]:
    """Columns allowed as model inputs. The single place where columns are excluded.

    ``extra`` names experiment-specific inputs (the temporal lag, importance probes)
    so they never become features by accident in the main comparison.
    """
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"Unknown feature set {feature_set!r}; expected one of {FEATURE_SETS}.")
    allowed = set(operational_feature_names()) | set(CALENDAR_FEATURES) | set(extra)
    if feature_set == FEATURE_SET_DISCLOSURE:
        allowed.difference_update(DISCLOSURE_DROP_COLS)
    return [column for column in df.columns if column in allowed]


def split_feature_types(df: pd.DataFrame, columns: list[str]) -> tuple[list[str], list[str]]:
    numeric = [c for c in columns if pd.api.types.is_numeric_dtype(df[c])]
    categorical = [c for c in columns if c not in numeric]
    return numeric, categorical


def build_xy(
    df: pd.DataFrame, target: str, feature_set: str, extra: tuple[str, ...] = ()
) -> tuple[pd.DataFrame, np.ndarray]:
    return df[feature_columns(df, feature_set, extra)], df[target].to_numpy()


def company_train_test_split(
    df: pd.DataFrame, fraction: float = TEST_COMPANY_FRACTION, seed: int = RANDOM_STATE
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out whole companies inside each sector, spread across its industries.

    A test row never shares a company with a training row, and every sector
    that has at least two companies contributes held-out companies. Inside a
    sector, companies are drawn round-robin across industries (in shuffled
    order), so the test industries differ in size by at most one company and
    no draw can hold out a single industry wholesale.
    """
    if not 0 < fraction < 1:
        raise ValueError("Holdout fraction must be between zero and one.")
    rng = np.random.default_rng(seed)
    test_ids: list[str] = []
    for _, sub in df.groupby(SECTOR_COL):
        companies = _industry_round_robin(sub, rng)
        if len(companies) < 2:
            continue
        n_test = int(round(len(companies) * fraction))
        n_test = min(max(n_test, 1), len(companies) - 1)
        test_ids.extend(companies[:n_test].tolist())

    if not test_ids:
        raise ValueError("Holding out a company requires at least two companies in one sector.")

    test_mask = df[COMPANY_COL].isin(set(test_ids))
    return df.loc[~test_mask].copy(), df.loc[test_mask].copy()


def _industry_round_robin(sector_rows: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
    """Companies of one sector, shuffled within industry, interleaved across industries."""
    if INDUSTRY_COL not in sector_rows.columns:
        companies = np.array(sorted(sector_rows[COMPANY_COL].unique()))
        rng.shuffle(companies)
        return companies
    groups = []
    for _, rows in sector_rows.groupby(INDUSTRY_COL, sort=True):
        members = np.array(sorted(rows[COMPANY_COL].unique()))
        rng.shuffle(members)
        groups.append(list(members))
    order = rng.permutation(len(groups))
    interleaved = []
    while any(groups):
        for i in order:
            if groups[i]:
                interleaved.append(groups[i].pop(0))
    return np.array(interleaved)


def make_preprocessor(
    numeric_features: list[str], categorical_features: list[str], drop_first: bool = False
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
        encoder = OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False,
            drop="first" if drop_first else None,
        )
        transformers.append(
            (
                "cat",
                Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("onehot", encoder)]),
                categorical_features,
            )
        )
    if not transformers:
        raise ValueError("No feature columns available for modeling.")
    return ColumnTransformer(transformers=transformers)


def uses_raw_frame(estimator) -> bool:
    """Estimators that build their own design from the raw feature frame."""
    return bool(getattr(estimator, "uses_raw_frame", False))


def make_model_pipeline(
    df: pd.DataFrame, feature_set: str, estimator, extra: tuple[str, ...] = ()
) -> Pipeline:
    """Preprocessing + estimator; everything is fit on training data only."""
    if uses_raw_frame(estimator):
        return Pipeline([("model", estimator)])
    numeric, categorical = split_feature_types(df, feature_columns(df, feature_set, extra))
    linear = isinstance(estimator, LINEAR_ESTIMATORS)
    if linear and INDUSTRY_COL in categorical:
        categorical = [column for column in categorical if column != SECTOR_COL]
    return Pipeline(
        [("prep", make_preprocessor(numeric, categorical, drop_first=linear)), ("model", estimator)]
    )
