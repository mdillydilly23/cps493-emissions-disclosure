import json
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from src.cluster_companies import company_features, run_kmeans
from src.config import (
    ANNUAL_INTENSITY_COL,
    COMPANY_COL,
    FEATURE_SETS,
    INTENSITY_COL,
    LEAKAGE_COLS,
    MANUFACTURING_SECTOR,
    REGRESSION_TARGET,
    RETAIL_SECTOR,
    SECTOR_COL,
    YEAR_COL,
)
from src.diagnostics import data_diagnostics, target_variance_decomposition
from src.evaluation import company_group_splits, cost_minimizing_threshold, illustrative_cost
from src.experiments import repeated_split_study, split_and_balance_study
from src.preprocess import add_sector_relative_targets
from src.temporal import LAG_COL, add_lag_features, run_temporal_check
from src.train_classification import classification_models
from src.train_classification import run_all_feature_sets as run_clf
from src.train_regression import regression_models
from src.train_regression import run_all_feature_sets as run_reg


@pytest.fixture
def small_grids(monkeypatch):
    """Two candidates per search: every code path runs, at a fraction of the cost."""
    monkeypatch.setattr("src.train_regression.TREE_PARAM_GRID", {"max_depth": [3, 5], "min_samples_leaf": [0.01]})
    monkeypatch.setattr("src.train_regression.HGB_PARAM_GRID", {"max_leaf_nodes": [7, 31], "min_samples_leaf": [20]})
    monkeypatch.setattr("src.train_regression.SECTOR_ALPHA_GRID", [0.01, 0.1])
    monkeypatch.setattr("src.train_classification.TREE_PARAM_GRID", {"max_depth": [3, 5], "min_samples_leaf": [0.01]})
    monkeypatch.setattr("src.train_classification.HGB_PARAM_GRID", {"max_leaf_nodes": [7], "min_samples_leaf": [20, 500]})
    monkeypatch.setattr("src.train_classification.C_GRID", [0.1, 1.0])
    monkeypatch.setattr("src.train_classification.RBF_PARAM_GRID", {"C": [1.0, 10.0], "gamma": [0.003]})
    monkeypatch.setattr("src.train_classification.SECTOR_C_GRID", [0.1, 1.0])


@pytest.mark.slow
def test_regression_end_to_end(split, small_grids, results_in_tmp):
    out = run_reg(*split)
    json.dumps(out, allow_nan=False)
    for feature_set in FEATURE_SETS:
        models = out["feature_sets"][feature_set]
        assert {"baseline_mean", "baseline_industry_mean", "linear_regression", "per_sector_lasso"} <= set(models)
        for name in ("baseline_industry_mean", "per_sector_lasso"):
            metrics = models[name]["metrics"]
            assert {"train", "test", "test_ci95", "cv", "test_by_sector"} <= set(metrics)
            low, high = metrics["test_ci95"]["rmse"]
            assert low <= metrics["test"]["rmse"] <= high
        assert models["per_sector_lasso"]["metrics"]["cv"]["source"] == "parameter search folds"
        assert set(models["parameter_searches"]) == {"decision_tree_limited", "hist_gradient_boosting", "per_sector_lasso"}
        probes = models["tree_probe_importance"]
        assert any(row["feature"].startswith("Probe_Noise_") for row in probes["columns"])
        assert {row["feature"] for row in models["feature_group_importance"]} >= {"activity", "management"}
        assert RETAIL_SECTOR in models["linear_regression"]["metrics"]["test_by_sector"]
    operational = out["feature_sets"]["operational"]
    assert (operational["per_sector_lasso"]["metrics"]["test"]["rmse"]
            < operational["baseline_industry_mean"]["metrics"]["test"]["rmse"])
    contrast = out["sector_linear_contrast"]
    for sector in (MANUFACTURING_SECTOR, RETAIL_SECTOR):
        names = {row["feature"] for row in contrast[sector]["coefficients"]}
        assert YEAR_COL not in names and "Company_Age_Years" not in names
        assert all(row["ci95"][0] <= row["coefficient"] <= row["ci95"][1] for row in contrast[sector]["coefficients"])
    assert (results_in_tmp / "regression_rmse_operational.png").exists()
    assert (results_in_tmp / "regression_scatter_per_sector_operational.png").exists()


@pytest.mark.slow
def test_classification_end_to_end(split, small_grids, results_in_tmp):
    out = run_clf(*split)
    json.dumps(out, allow_nan=False)
    for feature_set in FEATURE_SETS:
        models = out["feature_sets"][feature_set]
        assert {"baseline_industry_rate", "per_sector_logistic"} <= set(models)
        logit = models["logistic_regression"]
        assert logit["cost_tuned_threshold_test"]["threshold_rule"] == "median of per-fold optima"
        for name, search in models["parameter_searches"].items():
            assert search["selection_metric"] == "average_precision"
            assert models[name]["metrics"]["cv"]["source"] == "parameter search folds"
        assert "gamma" in models["parameter_searches"]["rbf_svc"]["best_params"]
        assert models["baseline_stratified"]["cost_tuned_threshold_test"] is None
        assert {"f1", "roc_auc", "average_precision"} <= set(logit["metrics"]["test_ci95"])
        assert (results_in_tmp / f"feature_weights_logistic_{feature_set}.png").exists()
    operational = out["feature_sets"]["operational"]
    assert (operational["per_sector_logistic"]["metrics"]["test"]["roc_auc"]
            > operational["baseline_stratified"]["metrics"]["test"]["roc_auc"])
    assert (results_in_tmp / "classification_roc_disclosure.png").exists()


def test_no_gradient_boosting_uses_row_level_early_stopping():
    estimators = [s.estimator for s in regression_models()] + [s.estimator for s in classification_models()]
    boosting = [e for e in estimators if isinstance(e, (HistGradientBoostingRegressor, HistGradientBoostingClassifier))]
    assert len(boosting) == 2 and all(e.early_stopping is False for e in boosting)


def test_rbf_search_tunes_gamma():
    spec = next(s for s in classification_models() if s.name == "rbf_svc")
    assert len(spec.search_grid["gamma"]) >= 3


def test_cost_threshold_prefers_catching_positives():
    y = np.array([0, 0, 0, 1, 1])
    score = np.array([0.1, 0.2, 0.6, 0.4, 0.9])
    cutoff = cost_minimizing_threshold(y, score)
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
    assert not (scores >= cost_minimizing_threshold(labels, scores)).any()


def test_grouped_cv_keeps_single_company_sector_in_training():
    panel = pd.DataFrame({COMPANY_COL: np.repeat(["A", "B", "C", "D"], 4),
                          SECTOR_COL: np.repeat(["Retail", "Retail", "Retail", "Energy"], 4)})
    splits = company_group_splits(panel)
    assert len(splits) == 3
    for train_idx, val_idx in splits:
        assert "Energy" in set(panel[SECTOR_COL].iloc[train_idx])
        assert set(panel[SECTOR_COL].iloc[val_idx]) == {"Retail"}


def test_lag_is_the_previous_company_year_intensity(df):
    lagged, lag_cols = add_lag_features(df)
    assert lag_cols == [LAG_COL]
    assert int(lagged[YEAR_COL].min()) == int(df[YEAR_COL].min()) + 1
    company = lagged[COMPANY_COL].iloc[0]
    year = int(lagged[YEAR_COL].max())
    prior = df.loc[(df[COMPANY_COL] == company) & (df[YEAR_COL] == year - 1), ANNUAL_INTENSITY_COL].iloc[0]
    row = lagged[(lagged[COMPANY_COL] == company) & (lagged[YEAR_COL] == year)]
    assert row[LAG_COL].nunique() == 1 and row[LAG_COL].iloc[0] == pytest.approx(prior)


def test_lag_join_does_not_depend_on_row_order():
    frame = pd.DataFrame({COMPANY_COL: ["A", "A"], YEAR_COL: [2023, 2022], ANNUAL_INTENSITY_COL: [9.0, 7.0]},
                         index=[32, 15])
    lagged, names = add_lag_features(frame)
    assert lagged[names[0]].tolist() == [7.0]


def test_temporal_check_puts_the_lag_on_the_target_scale(df):
    out = run_temporal_check(df)
    json.dumps(out)
    assert "skipped" not in out
    metrics = out["test_metrics"]
    assert {"last_year_persistence", "linear_regression_with_lags"} <= set(metrics)
    # On the target's scale a linear model can use the lag: it beats the unlagged fit.
    assert metrics["linear_regression_with_lags"]["rmse"] < metrics["linear_regression_no_lags"]["rmse"]


def test_kmeans_reports_both_views_and_structure(df, results_in_tmp):
    frame = company_features(df)
    features = set(frame.columns) - {"mean_emissions", "sector", "industry", COMPANY_COL}
    assert not features & set(LEAKAGE_COLS)
    physical = company_features(df, physical=True)
    assert not {"Recordable_Injury_Rate", "Operating_Margin"} & set(physical.columns)
    out = run_kmeans(df)
    json.dumps(out)
    for view in ("all_features", "physical_unit_aware"):
        result = out[view]
        assert str(result["chosen_k"]) in result["silhouette_by_k"]
        assert result["structure"] in {"weak or none", "present"}
        within = result["within_heavy_manufacturing"]
        assert within["n_companies"] == df.loc[df[SECTOR_COL] == MANUFACTURING_SECTOR, COMPANY_COL].nunique()
        assert within["industry_purity_by_chance"] == pytest.approx(1 / 3)
    assert out["all_features"]["sector_purity"] > 0.8
    assert (results_in_tmp / "kmeans_elbow_all_features.png").exists()


def test_diagnostics_describe_sector_gap_feature_count_and_signal(df):
    out = data_diagnostics(df)
    json.dumps(out)
    assert out["n_features_stored"] == 60
    assert out["features_by_signal"] == {"noise": 18, "driver": 22, "proxy": 18, "indirect": 2}
    assert out["manufacturing_to_retail_intensity_ratio"] >= 10
    assert out["max_abs_feature_correlation"] < 0.90
    assert sum(out["features_by_group"].values()) == out["n_features_stored"]


def test_variance_decomposition_shares_sum_to_one(df):
    labeled, _ = add_sector_relative_targets(df, df)
    out = target_variance_decomposition(labeled)
    shares = [v for k, v in out.items() if k.endswith("_share")]
    assert sum(shares) == pytest.approx(1.0)
    assert out["within_company_year_share"] == pytest.approx(0.0, abs=1e-9)


def test_driver_control_is_fit_to_training_companies(split, results_in_tmp):
    from src.driver_recovery import driver_recovery

    out = driver_recovery(*split)
    assert out["unit"] == "company-year"
    for name in ("industry_mean", "sector_driver_linear"):
        assert {"rmse", "r2"} <= out["test"][name].keys()
        assert {"rmse_mean", "r2_mean"} <= out["cv"][name].keys()
    assert out["test"]["sector_driver_linear"]["rmse"] < out["test"]["industry_mean"]["rmse"]
    assert (results_in_tmp / "feature_weights_sector_drivers.png").exists()


def test_split_and_balance_study_stays_inside_development(split):
    train, test = split
    out = split_and_balance_study(train)
    assert len(out["runs"]) == 9
    used = set(train[COMPANY_COL])
    assert all(run["n_train_companies"] < len(used) for run in out["runs"])
    assert not used & set(test[COMPANY_COL])


def test_repeated_split_study_summarizes_each_model(df, monkeypatch):
    monkeypatch.setattr("src.experiments.SECTOR_ALPHA_GRID", [0.01, 0.1])
    thin = df[df["Date"].str[-2:].isin(["01", "15"])]
    out = repeated_split_study(thin, seeds=(42, 43))
    json.dumps(out)
    summary = pd.DataFrame(out["summary"])
    assert set(summary["model"]) == {"baseline_industry_mean", "linear_regression", "per_sector_lasso"}
    assert len(out["runs"]) == 2 * len(FEATURE_SETS) * 3


def test_model_command_writes_one_json(monkeypatch, raw_df, results_in_tmp):
    from src.cli import model_command

    thin = raw_df[raw_df["Date"].str[-2:] == "01"]
    monkeypatch.setattr("src.cli.load_dataset", lambda: thin)
    monkeypatch.setattr(sys, "argv", ["run_regression.py", "--model", "baseline_industry_mean",
                                      "--feature-set", "disclosure"])
    model_command("regression", ["baseline_industry_mean"], run_reg)
    written = json.loads((results_in_tmp / "regression_baseline_industry_mean_disclosure.json").read_text())
    assert set(written["feature_sets"]) == {"disclosure"}
    assert REGRESSION_TARGET == written["feature_sets"]["disclosure"]["baseline_industry_mean"]["target"]
    assert INTENSITY_COL not in written


def test_controls_are_reproducible_company_draws(split):
    from src.config import DATASET_SEED, RANDOM_STATE
    from src.experiments import CONTROL_SEED, _control_features

    train, test = split
    controls = _control_features(train[COMPANY_COL])
    assert CONTROL_SEED not in (DATASET_SEED, RANDOM_STATE)
    assert controls.shape == (train[COMPANY_COL].nunique(), 25)
    assert controls.index.is_unique and set(controls.index).isdisjoint(test[COMPANY_COL])
    ids = train[COMPANY_COL].drop_duplicates().sample(frac=1, random_state=5)
    pd.testing.assert_frame_equal(controls, _control_features(ids))
    expected = np.random.default_rng(CONTROL_SEED).standard_normal(controls.shape)
    np.testing.assert_array_equal(controls.to_numpy(), expected)
    joined = train[[COMPANY_COL]].join(controls, on=COMPANY_COL)
    assert joined.groupby(COMPANY_COL).nunique().eq(1).all().all()


def test_negative_control_compares_industry_with_and_without_noise(split):
    from src.experiments import negative_control_study

    out = negative_control_study(split[0])
    json.dumps(out, allow_nan=False)
    assert len(out["noise_features"]) == 25
    assert set(out["results"]) == {"industry_only", "industry_plus_noise", "industry_plus_esg",
                                   "disclosure_set", "operational_set"}
    assert set(out["noise_features"]).isdisjoint(split[0].columns)
    assert set(out["esg_features"]) <= set(split[0].columns)
    assert out["results"]["industry_plus_esg"]["n_features"] == 20
    assert out["results"]["operational_set"]["n_features"] == 63
    assert out["results"]["disclosure_set"]["n_features"] == 48
    assert out["results"]["industry_plus_noise"]["n_features"] == 26


def test_only_reruns_the_named_stages_and_keeps_the_rest(monkeypatch, raw_df, results_in_tmp):
    from scripts import run_preliminary

    thin = raw_df[raw_df["Date"].str[-2:] == "01"]
    monkeypatch.setattr(run_preliminary, "load_dataset", lambda: thin)
    previous = {"regression": {"kept": True}, "stage_seconds": {"regression": 99.0}}
    payload = run_preliminary.build_comparison(("kmeans",), previous)
    assert payload["regression"] == {"kept": True}
    assert "kmeans" in payload and "classification" not in payload
    assert payload["stage_seconds"]["regression"] == 99.0
    assert set(payload["stage_seconds"]) == {"regression", "load_and_split", "kmeans"}
