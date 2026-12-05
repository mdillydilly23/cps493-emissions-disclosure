"""Temporal check: does last year's intensity help predict this year's?

Trains on earlier reporting years and tests on later ones, with and without
each company's intensity on the same calendar date one year earlier. The main
experiments treat each company-day on its own; this is the forecasting-style
comparison.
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
    INTENSITY_COL,
    RANDOM_STATE,
    REGRESSION_TARGET,
    TIME_SPLIT_TEST_START_YEAR,
    YEAR_COL,
)
from src.evaluation import regression_metrics
from src.preprocess import add_sector_relative_targets, build_xy, make_model_pipeline


def _one_year_earlier(dates: pd.Series) -> pd.Series:
    """Same month and day in the previous year. Feb 29 falls back to Feb 28."""
    dates = pd.to_datetime(dates)
    year = dates.dt.year - 1
    month = dates.dt.month
    day = dates.dt.day
    not_leap = ~((year % 4 == 0) & ((year % 100 != 0) | (year % 400 == 0)))
    day = day.mask((month == 2) & (day == 29) & not_leap, 28)
    return pd.to_datetime({"year": year.to_numpy(), "month": month.to_numpy(), "day": day.to_numpy()})


def add_lag_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Add intensity from the same calendar date one year earlier.

    The first reporting year has no lag and is dropped. Feb 29 uses Feb 28 of
    the previous year when that year is not a leap year.
    """
    out = df.copy()
    out[DATE_COL] = pd.to_datetime(out[DATE_COL], format="mixed").dt.normalize()
    lookup = out[[COMPANY_COL, DATE_COL, INTENSITY_COL]].rename(
        columns={DATE_COL: "_prior_date", INTENSITY_COL: "Intensity_Lag_1y"}
    )
    out["_prior_date"] = _one_year_earlier(out[DATE_COL])
    out = out.merge(lookup, on=[COMPANY_COL, "_prior_date"], how="left", validate="many_to_one")
    out = out.drop(columns=["_prior_date"]).sort_values([COMPANY_COL, DATE_COL])
    lag_cols = ["Intensity_Lag_1y"]
    return out.dropna(subset=lag_cols).reset_index(drop=True), lag_cols


def run_temporal_check(df: pd.DataFrame) -> dict:
    if YEAR_COL not in df.columns or df[YEAR_COL].isna().all():
        return {"skipped": True, "reason": "No usable reporting year."}

    lagged, lag_cols = add_lag_features(df)
    train = lagged[lagged[YEAR_COL] < TIME_SPLIT_TEST_START_YEAR]
    test = lagged[lagged[YEAR_COL] >= TIME_SPLIT_TEST_START_YEAR]
    if len(train) < 50 or len(test) < 50:
        return {"skipped": True, "reason": "Too few rows on one side of the time split."}
    train, test = add_sector_relative_targets(train, test)

    def score(estimator, with_lags: bool) -> dict[str, float]:
        tr = train if with_lags else train.drop(columns=lag_cols)
        te = test if with_lags else test.drop(columns=lag_cols)
        x_train, y_train = build_xy(tr, REGRESSION_TARGET, FEATURE_SET_DISCLOSURE)
        x_test, y_test = build_xy(te, REGRESSION_TARGET, FEATURE_SET_DISCLOSURE)
        pipe = make_model_pipeline(tr, FEATURE_SET_DISCLOSURE, estimator)
        return regression_metrics(y_test, pipe.fit(x_train, y_train).predict(x_test))

    def boosting() -> HistGradientBoostingRegressor:
        return HistGradientBoostingRegressor(random_state=RANDOM_STATE)

    return {
        "feature_set": FEATURE_SET_DISCLOSURE,
        "split": (
            f"train years < {TIME_SPLIT_TEST_START_YEAR}, "
            f"test years >= {TIME_SPLIT_TEST_START_YEAR}"
        ),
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
