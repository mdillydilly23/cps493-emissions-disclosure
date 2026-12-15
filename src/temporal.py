"""Temporal check: does last year's intensity help predict this year's?

Trains on earlier reporting years and tests on later ones, with and without each
company's company-year intensity from the previous reporting year. The lag enters
on the target's scale: log(last year's intensity / training sector median). Run it
on development companies so the locked test companies stay untouched.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression

from src.config import (
    ANNUAL_INTENSITY_COL,
    COMPANY_COL,
    FEATURE_SET_DISCLOSURE,
    RANDOM_STATE,
    REGRESSION_TARGET,
    SECTOR_COL,
    TIME_SPLIT_TEST_START_YEAR,
    YEAR_COL,
)
from src.evaluation import regression_metrics
from src.preprocess import apply_sector_targets, build_xy, make_model_pipeline, sector_baselines

LAG_COL = "Intensity_Lag_1y"


def add_lag_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Attach the previous reporting year's company-year intensity. The first year is dropped."""
    annual = (
        df.groupby([COMPANY_COL, YEAR_COL])[ANNUAL_INTENSITY_COL].first().reset_index()
        .rename(columns={ANNUAL_INTENSITY_COL: LAG_COL})
    )
    annual[YEAR_COL] = annual[YEAR_COL] + 1
    out = df.merge(annual, on=[COMPANY_COL, YEAR_COL], how="left", validate="many_to_one")
    return out.dropna(subset=[LAG_COL]).reset_index(drop=True), [LAG_COL]


TEMPORAL_MODELS = {
    "baseline_mean": (DummyRegressor, False),
    "linear_regression_no_lags": (LinearRegression, False),
    "linear_regression_with_lags": (LinearRegression, True),
    "hist_gradient_boosting_no_lags": (HistGradientBoostingRegressor, False),
    "hist_gradient_boosting_with_lags": (HistGradientBoostingRegressor, True),
}


def run_temporal_check(df: pd.DataFrame, model: str | None = None) -> dict:
    if model is not None and model not in {*TEMPORAL_MODELS, "last_year_persistence"}:
        raise ValueError(f"Unknown temporal model {model!r}")
    lagged, lag_cols = add_lag_features(df)
    train = lagged[lagged[YEAR_COL] < TIME_SPLIT_TEST_START_YEAR]
    test = lagged[lagged[YEAR_COL] >= TIME_SPLIT_TEST_START_YEAR]
    if len(train) < 50 or len(test) < 50:
        return {"skipped": True, "reason": "Too few rows on one side of the time split."}
    baselines = sector_baselines(train)
    train = apply_sector_targets(train, baselines)
    test = apply_sector_targets(test, baselines)
    medians = baselines["median"]
    for frame in (train, test):
        frame[LAG_COL] = np.log(frame[LAG_COL] / frame[SECTOR_COL].map(medians))

    def score(estimator, with_lags: bool) -> dict[str, float]:
        extra = tuple(lag_cols) if with_lags else ()
        x_train, y_train = build_xy(train, REGRESSION_TARGET, FEATURE_SET_DISCLOSURE, extra)
        x_test, y_test = build_xy(test, REGRESSION_TARGET, FEATURE_SET_DISCLOSURE, extra)
        pipe = make_model_pipeline(train, FEATURE_SET_DISCLOSURE, estimator, extra)
        return regression_metrics(y_test, pipe.fit(x_train, y_train).predict(x_test))

    metrics = {}
    if model in (None, "last_year_persistence"):
        metrics["last_year_persistence"] = regression_metrics(test[REGRESSION_TARGET], test[LAG_COL])
    for name, (factory, with_lags) in TEMPORAL_MODELS.items():
        if model is None or name == model:
            kwargs = ({"random_state": RANDOM_STATE, "early_stopping": False}
                      if factory is HistGradientBoostingRegressor else {})
            metrics[name] = score(factory(**kwargs), with_lags)

    return {
        "feature_set": FEATURE_SET_DISCLOSURE,
        "split": f"train years < {TIME_SPLIT_TEST_START_YEAR}, test years >= {TIME_SPLIT_TEST_START_YEAR}",
        "companies": "development companies only",
        "lag_features": lag_cols,
        "lag_scale": "log(previous company-year intensity / training sector median)",
        "n_train_rows": int(len(train)),
        "n_test_rows": int(len(test)),
        "test_metrics": metrics,
    }
