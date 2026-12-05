import json

import numpy as np
import pandas as pd
import pytest
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from src.cluster_companies import company_features, run_kmeans
from src.config import (
    CLASSIFICATION_TARGET,
    COMPANY_COL,
    DATE_COL,
    FEATURE_SET_OPERATIONAL,
    FEATURE_SETS,
    INTENSITY_COL,
    LEAKAGE_COLS,
    MANUFACTURING_SECTOR,
    REGRESSION_TARGET,
    RETAIL_SECTOR,
    SECTOR_COL,
    YEAR_COL,
)
from src.diagnostics import data_diagnostics
from src.evaluation import (
    company_group_splits,
    cost_minimizing_threshold,
    illustrative_cost,
    tune_tree,
)
from src.preprocess import company_train_test_split
from src.temporal import add_lag_features, run_temporal_check
from src.train_classification import run_all_feature_sets as run_clf
from src.train_regression import run_all_feature_sets as run_reg


@pytest.fixture(scope="module")
def split(df):
    # Cover every company and reporting year while keeping multi-model CI practical.
    return company_train_test_split(df[df[DATE_COL].str[-2:].isin(["01", "15"])])


def test_regression_end_to_end(split, results_in_tmp):
    out = run_reg(*split)
    json.dumps(out)
    for feature_set in FEATURE_SETS:
        models = out["feature_sets"][feature_set]
        assert {"baseline_mean", "linear_regression", "random_forest"} <= set(models)
        for name in ("baseline_mean", "linear_regression"):
            assert {"train", "test", "cv", "test_by_sector"} <= set(models[name]["metrics"])
        assert {"rmse_mean", "r2_mean"} <= set(models["linear_regression"]["metrics"]["cv"])
        assert models["tree_best_params"]
        assert RETAIL_SECTOR in models["linear_regression"]["metrics"]["test_by_sector"]
    operational = out["feature_sets"]["operational"]
    assert (
        operational["linear_regression"]["metrics"]["test"]["rmse"]
        < operational["baseline_mean"]["metrics"]["test"]["rmse"]
    )
    contrast = out["sector_linear_contrast"]
    manufacturing = {row["feature"] for row in contrast[MANUFACTURING_SECTOR]["coefficients"][:8]}
    retail = {row["feature"] for row in contrast[RETAIL_SECTOR]["coefficients"][:8]}
    assert manufacturing & {
        "Fuel_Consumption_GJ",
        "Thermal_Efficiency_Percent",
        "Process_Throughput_Tonnes",
        "Recycled_Input_Share",
    }
    assert retail & {
        "Purchased_Electricity_MWh",
        "Renewable_Electricity_Share",
        "Floor_Area_m2",
    }
    assert (results_in_tmp / "regression_rmse_operational.png").exists()


def test_classification_end_to_end(split, results_in_tmp):
    out = run_clf(*split)
    json.dumps(out)
    for feature_set in FEATURE_SETS:
        models = out["feature_sets"][feature_set]
        logit = models["logistic_regression"]
        assert logit["cost_tuned_threshold_test"] is not None
        for name in ("logistic_regression", "linear_svc", "rbf_svc"):
            search = models["parameter_searches"][name]
            assert len(search["candidates"]) == 3
            assert search["best_params"] == max(search["candidates"], key=lambda r: r["f1_mean"])["params"]
        assert (results_in_tmp / f"feature_weights_logistic_{feature_set}.png").exists()
        assert models["baseline_stratified"]["cost_tuned_threshold_test"] is None
        assert np.isfinite(models["rbf_svc"]["metrics"]["cv"]["f1_mean"])
    operational = out["feature_sets"]["operational"]
    assert (
        operational["logistic_regression"]["metrics"]["test"]["roc_auc"]
        > operational["baseline_stratified"]["metrics"]["test"]["roc_auc"]
    )
    assert (results_in_tmp / "classification_roc_disclosure.png").exists()


def test_cost_threshold_prefers_catching_positives():
    y = np.array([0, 0, 0, 1, 1])
    score = np.array([0.1, 0.2, 0.6, 0.4, 0.9])
    cutoff = cost_minimizing_threshold(y, score)
    # Missing the 0.4 positive costs 5; one false alarm at 0.6 costs 1.
    assert 0.2 < cutoff <= 0.4
    cost = illustrative_cost(y, (score >= cutoff).astype(int))
    assert cost["false_negatives"] == 0 and cost["illustrative_cost"] == 1


def test_cost_threshold_checks_scores_between_quantiles():
    scores = np.arange(1001, dtype=float)
    labels = (scores == 999).astype(int)
    assert cost_minimizing_threshold(labels, scores) == 999


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_cost_threshold_can_reject_all_tied_scores(dtype):
    scores = np.full(7, 0.8, dtype=dtype)
    labels = np.array([0, 0, 0, 0, 0, 0, 1])
    cutoff = cost_minimizing_threshold(labels, scores)
    assert not (scores >= cutoff).any()


@pytest.fixture
def uneven_sector_panel():
    return pd.DataFrame({
        COMPANY_COL: np.repeat(["A", "B", "C", "D"], 4),
        SECTOR_COL: np.repeat(["Retail", "Retail", "Retail", "Energy"], 4),
        INTENSITY_COL: np.tile([1.0, 2.0, 3.0, 10.0], 4) + np.repeat([0.0, 0.1, 0.2, 0.3], 4),
        "Employees": np.tile([10, 20, 30, 40], 4),
    })


def test_grouped_cv_keeps_single_company_sector_in_training(uneven_sector_panel):
    sectors = uneven_sector_panel[SECTOR_COL]
    splits = company_group_splits(uneven_sector_panel)
    assert len(splits) == 3
    for train_idx, val_idx in splits:
        assert "Energy" in set(sectors.iloc[train_idx])
        assert set(sectors.iloc[val_idx]) == {"Retail"}


@pytest.mark.parametrize(
    "target, estimator, scoring",
    [
        (CLASSIFICATION_TARGET, DecisionTreeClassifier(), "f1"),
        (REGRESSION_TARGET, DecisionTreeRegressor(), "neg_root_mean_squared_error"),
    ],
)
def test_tree_tuning_rebuilds_targets_from_fold_training(uneven_sector_panel, target, estimator, scoring):
    uneven_sector_panel[target] = np.nan
    params = tune_tree(uneven_sector_panel, target, FEATURE_SET_OPERATIONAL, estimator, scoring)
    assert set(params) == {"max_depth", "min_samples_leaf"}


def test_lag_lookup_uses_calendar_days_with_mixed_times():
    frame = pd.DataFrame({
        COMPANY_COL: ["A", "A"],
        DATE_COL: ["2022-06-03 13:45:00", "2023-06-03"],
        INTENSITY_COL: [10.0, 20.0],
    })
    lagged, lag_cols = add_lag_features(frame)
    assert lagged[lag_cols[0]].tolist() == [10.0]


def test_lag_features_use_the_same_date_last_year(df):
    lagged, lag_cols = add_lag_features(df)
    assert lag_cols == ["Intensity_Lag_1y"]
    assert not lagged[lag_cols].isna().any().any()
    assert int(lagged[YEAR_COL].min()) == int(df[YEAR_COL].min()) + 1
    company = lagged[COMPANY_COL].iloc[0]
    original = df[df[COMPANY_COL] == company].copy()
    original[DATE_COL] = pd.to_datetime(original[DATE_COL])
    sample = lagged[lagged[COMPANY_COL] == company]
    sample = sample[sample[DATE_COL].dt.month == 6].iloc[0]
    prior = sample[DATE_COL] - pd.DateOffset(years=1)
    expected = original.loc[original[DATE_COL] == prior, INTENSITY_COL].iloc[0]
    assert sample["Intensity_Lag_1y"] == pytest.approx(expected)


def test_temporal_check_reports_lagged_and_unlagged_models(df):
    out = run_temporal_check(df)
    json.dumps(out)
    assert "skipped" not in out
    assert {"baseline_mean", "linear_regression_with_lags"} <= set(out["test_metrics"])


def test_kmeans_holds_out_sector_labels_and_emissions(df, results_in_tmp):
    frame = company_features(df)
    features = set(frame.columns) - {"mean_emissions", "sector", "industry", COMPANY_COL}
    assert not features & set(LEAKAGE_COLS)
    assert "Sector" not in features
    out = run_kmeans(df)
    json.dumps(out)
    assert str(out["chosen_k"]) in out["silhouette_by_k"]
    assert sum(c["n_companies"] for c in out["cluster_summary"]) == out["n_companies"]
    assert out["sector_purity"] > 0.8
    within = out["within_heavy_manufacturing"]
    assert within["n_companies"] == df.loc[df["Sector"] == MANUFACTURING_SECTOR, COMPANY_COL].nunique()
    assert (results_in_tmp / "kmeans_elbow.png").exists()
    assert (results_in_tmp / "kmeans_elbow_heavy_manufacturing.png").exists()


def test_diagnostics_describe_sector_gap_and_feature_count(df):
    out = data_diagnostics(df)
    json.dumps(out)
    assert out["n_features_operational"] >= 50
    assert out["sector_nunique_per_company_max"] == 1
    assert out["industry_nunique_per_company_max"] == 1
    assert out["manufacturing_to_retail_intensity_ratio"] >= 10
    assert out["max_abs_feature_correlation"] < 0.90
    assert sum(out["features_by_group"].values()) == out["n_features_operational"]


def test_candidate_selection_reports_both_regression_scores(uneven_sector_panel):
    from src.evaluation import parameter_search

    report = parameter_search(
        uneven_sector_panel, REGRESSION_TARGET, FEATURE_SET_OPERATIONAL,
        DecisionTreeRegressor(random_state=42), {"max_depth": [1, 2]},
    )
    assert report["folds"] == 3
    assert len(report["candidates"]) == 2
    best = min(report["candidates"], key=lambda row: row["rmse_mean"])
    assert best["params"] == report["best_params"]
    for row in report["candidates"]:
        assert np.isfinite([row["rmse_mean"], row["r2_mean"], row["r2_std"]]).all()


def test_calendar_lag_respects_filtered_index():
    frame = pd.DataFrame({
        COMPANY_COL: ["A", "A"], DATE_COL: ["2022-02-28", "2023-02-28"],
        INTENSITY_COL: [7.0, 9.0],
    }, index=[15, 32])
    lagged, names = add_lag_features(frame)
    assert lagged[names[0]].tolist() == [7.0]


def test_driver_control_is_fit_to_training_companies(split, results_in_tmp):
    from src.driver_recovery import driver_recovery

    out = driver_recovery(*split)
    for name in ("industry_mean", "sector_driver_linear"):
        assert {"rmse", "r2"} <= out["test"][name].keys()
        assert {"rmse_mean", "r2_mean"} <= out["cv"][name].keys()
    assert out["test"]["sector_driver_linear"]["rmse"] < out["test"]["industry_mean"]["rmse"]
    assert (results_in_tmp / "feature_weights_sector_drivers.png").exists()


def test_leap_day_lag_uses_previous_february_28():
    dates = pd.to_datetime(["2023-02-28", "2024-02-28", "2024-02-29"], utc=True)
    frame = pd.DataFrame({COMPANY_COL: "A", DATE_COL: dates, INTENSITY_COL: [8., 9., 10.]})
    out, names = add_lag_features(frame)
    assert out[names[0]].tolist() == [8., 8.]
