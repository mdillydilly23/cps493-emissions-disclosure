import json

import numpy as np
import pytest

from src.cluster_companies import company_features, run_kmeans
from src.config import (
    COMPANY_COL,
    DISCLOSURE_DROP_COLS,
    FEATURE_SETS,
    LEAKAGE_COLS,
    REGRESSION_TARGET,
)
from src.diagnostics import data_diagnostics
from src.evaluation import cost_minimizing_threshold, illustrative_cost
from src.preprocess import company_train_test_split
from src.temporal import add_lag_features, run_temporal_check
from src.train_classification import run_all_feature_sets as run_clf
from src.train_regression import run_all_feature_sets as run_reg


@pytest.fixture(scope="module")
def split(df):
    return company_train_test_split(df)


def test_regression_end_to_end(split, results_in_tmp):
    out = run_reg(*split)
    json.dumps(out)  # must be serializable
    for feature_set in FEATURE_SETS:
        models = out["feature_sets"][feature_set]
        assert {"baseline_mean", "linear_regression", "random_forest"} <= set(models)
        for name in ("baseline_mean", "linear_regression"):
            assert {"train", "test", "cv"} <= set(models[name]["metrics"])
        assert models["tree_best_params"]
    # Emissions are driven by non-renewable energy, so the operational linear model
    # must clearly beat the mean baseline.
    operational = out["feature_sets"]["operational"]
    assert (
        operational["linear_regression"]["metrics"]["test"]["rmse"]
        < 0.7 * operational["baseline_mean"]["metrics"]["test"]["rmse"]
    )
    assert (results_in_tmp / "regression_rmse_operational.png").exists()


def test_classification_end_to_end(split, results_in_tmp):
    out = run_clf(*split)
    json.dumps(out)
    for feature_set in FEATURE_SETS:
        models = out["feature_sets"][feature_set]
        logit = models["logistic_regression"]
        assert logit["cost_tuned_threshold_test"] is not None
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


def test_lag_features_only_use_earlier_days(df):
    lagged, lag_cols = add_lag_features(df)
    assert not lagged[lag_cols].isna().any().any()
    company = lagged[COMPANY_COL].iloc[0]
    original = df[df[COMPANY_COL] == company].sort_values("Date")[REGRESSION_TARGET]
    rows = lagged[lagged[COMPANY_COL] == company]
    assert np.allclose(rows["Emissions_Lag_1d"], original.shift(1).loc[rows.index])


def test_temporal_check_reports_lagged_and_unlagged_models(df):
    out = run_temporal_check(df)
    json.dumps(out)
    assert {"baseline_mean", "linear_regression_with_lags"} <= set(out["test_metrics"])


def test_kmeans_holds_out_emissions_and_energy(df, results_in_tmp):
    features = set(company_features(df).columns) - {"mean_emissions"}
    assert not features & {*LEAKAGE_COLS, *DISCLOSURE_DROP_COLS}
    out = run_kmeans(df)
    json.dumps(out)
    assert str(out["chosen_k"]) in out["silhouette_by_k"]
    assert sum(c["n_companies"] for c in out["cluster_summary"]) == out["n_companies"]


def test_diagnostics_detect_target_derived_tax(df):
    out = data_diagnostics(df)
    json.dumps(out)
    assert 20 <= out["carbon_tax_per_tonne"]["min"] <= out["carbon_tax_per_tonne"]["max"] <= 50
    assert out["mean_distinct_values_per_company"]["Sector"] == 1.0
