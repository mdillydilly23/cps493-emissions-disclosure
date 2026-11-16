"""Temporal check: does knowing a company's recent emissions help predict today's?

Trains on the early months and tests on the late months, with and without lagged
emissions as extra features. The main experiments treat each day independently;
this is the forecasting-style comparison.
"""

from __future__ import annotations

import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression

from src.config import (
    COMPANY_COL,
    DATE_COL,
    FEATURE_SET_DISCLOSURE,
    LAG_DAYS,
    RANDOM_STATE,
    REGRESSION_TARGET,
    ROLLING_WINDOW_DAYS,
    TIME_SPLIT_TEST_START_MONTH,
)
from src.evaluation import regression_metrics
from src.preprocess import build_xy, make_model_pipeline


def add_lag_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Add each company's past emissions. Every lag column uses strictly earlier days."""
    out = df.sort_values([COMPANY_COL, DATE_COL]).copy()
    by_company = out.groupby(COMPANY_COL)[REGRESSION_TARGET]
    lag_cols: list[str] = []
    for days in LAG_DAYS:
        col = f"Emissions_Lag_{days}d"
        out[col] = by_company.shift(days)
        lag_cols.append(col)
    rolling_col = f"Emissions_Rolling_Mean_{ROLLING_WINDOW_DAYS}d"
    out[rolling_col] = by_company.transform(
        lambda s: s.shift(1).rolling(ROLLING_WINDOW_DAYS).mean()
    )
    lag_cols.append(rolling_col)
    return out.dropna(subset=lag_cols), lag_cols


def run_temporal_check(df: pd.DataFrame) -> dict:
    if DATE_COL not in df.columns or df[DATE_COL].isna().all():
        return {"skipped": True, "reason": "No usable Date column."}

    lagged, lag_cols = add_lag_features(df)
    is_test = lagged[DATE_COL].dt.month >= TIME_SPLIT_TEST_START_MONTH
    train, test = lagged[~is_test], lagged[is_test]
    if len(train) < 50 or len(test) < 50:
        return {"skipped": True, "reason": "Too few rows on one side of the time split."}

    def score(estimator, with_lags: bool) -> dict[str, float]:
        tr = train if with_lags else train.drop(columns=lag_cols)
        te = test if with_lags else test.drop(columns=lag_cols)
        X_tr, y_tr = build_xy(tr, REGRESSION_TARGET, FEATURE_SET_DISCLOSURE)
        X_te, y_te = build_xy(te, REGRESSION_TARGET, FEATURE_SET_DISCLOSURE)
        pipe = make_model_pipeline(tr, FEATURE_SET_DISCLOSURE, estimator)
        return regression_metrics(y_te, pipe.fit(X_tr, y_tr).predict(X_te))

    def boosting() -> HistGradientBoostingRegressor:
        return HistGradientBoostingRegressor(random_state=RANDOM_STATE)

    return {
        "feature_set": FEATURE_SET_DISCLOSURE,
        "split": f"train months < {TIME_SPLIT_TEST_START_MONTH}, test months >= {TIME_SPLIT_TEST_START_MONTH}",
        "lag_features": lag_cols,
        "n_train_rows": int(len(train)),
        "n_test_rows": int(len(test)),
        "test_metrics": {
            "baseline_mean": score(DummyRegressor(strategy="mean"), with_lags=False),
            "linear_regression_no_lags": score(LinearRegression(), with_lags=False),
            "linear_regression_with_lags": score(LinearRegression(), with_lags=True),
            "hist_gradient_boosting_no_lags": score(boosting(), with_lags=False),
            "hist_gradient_boosting_with_lags": score(boosting(), with_lags=True),
        },
    }
