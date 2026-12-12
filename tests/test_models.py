"""Raw-frame estimators, uncertainty helpers, selection rules, and exports."""
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.tree import DecisionTreeRegressor

from src.config import (
    ANNUAL_INTENSITY_COL,
    CLASSIFICATION_TARGET,
    COMPANY_COL,
    FEATURE_SET_OPERATIONAL,
    INDUSTRY_COL,
    INTENSITY_COL,
    REGRESSION_TARGET,
    SECTOR_COL,
    YEAR_COL,
)
from src.evaluation import (
    classification_ci,
    company_group_splits,
    fold_median_threshold,
    parameter_search,
    regression_ci,
)
from src.models import GroupMeanRegressor, GroupRateClassifier, PerSectorLasso, PerSectorLogistic
from src.preprocess import add_sector_relative_targets, build_xy
from src.reporting import environment_metadata, export_tables


@pytest.fixture(scope="module")
def labeled(split):
    return add_sector_relative_targets(*split)


def test_group_baselines_use_training_groups_only():
    X = pd.DataFrame({INDUSTRY_COL: ["Steel", "Steel", "Retail", "Unseen"]})
    reg = GroupMeanRegressor().fit(X.iloc[:3], [1.0, 3.0, 10.0])
    assert reg.predict(X).tolist() == [2.0, 2.0, 10.0, pytest.approx(14 / 3)]
    clf = GroupRateClassifier().fit(X.iloc[:3], [1, 0, 1])
    assert clf.predict_proba(X)[:, 1].tolist() == [0.5, 0.5, 1.0, pytest.approx(2 / 3)]
    assert clf.predict(X).tolist() == [1, 1, 1, 1]


@pytest.mark.parametrize("estimator", [PerSectorLasso(alpha=0.01), PerSectorLogistic(C=1.0)])
def test_per_sector_models_clone_fit_and_predict(labeled, estimator):
    train, test = labeled
    target = REGRESSION_TARGET if isinstance(estimator, PerSectorLasso) else CLASSIFICATION_TARGET
    X, y = build_xy(train, target, FEATURE_SET_OPERATIONAL)
    Xt, _ = build_xy(test, target, FEATURE_SET_OPERATIONAL)
    fitted = clone(estimator).fit(X, y)
    assert set(fitted.models_) == set(train[SECTOR_COL])
    out = fitted.predict(Xt)
    assert len(out) == len(Xt) and np.isfinite(out).all()
    unseen = Xt.head(3).assign(**{SECTOR_COL: "Unseen sector"})
    assert np.isfinite(fitted.predict(unseen)).all()


def test_per_sector_logistic_handles_a_one_class_sector(labeled):
    train, _ = labeled
    X, y = build_xy(train, CLASSIFICATION_TARGET, FEATURE_SET_OPERATIONAL)
    y = y.copy()
    retail = (X[SECTOR_COL] == "Retail").to_numpy()
    y[retail] = 0
    model = PerSectorLogistic().fit(X, y)
    assert np.allclose(model.predict_proba(X[retail])[:, 1], 0.0)


def test_regression_interval_brackets_the_point_estimate():
    rng = np.random.default_rng(0)
    companies = np.repeat(np.arange(30), 40)
    y = rng.normal(size=1200) + companies * 0.05
    pred = y + rng.normal(scale=0.5, size=1200)
    ci = regression_ci(y, pred, companies, n_boot=300)
    rmse = np.sqrt(np.mean((y - pred) ** 2))
    assert ci["rmse"][0] < rmse < ci["rmse"][1]
    assert ci["r2"][0] < ci["r2"][1]


def test_classification_interval_reports_threshold_free_scores():
    rng = np.random.default_rng(1)
    companies = np.repeat(np.arange(20), 30)
    y = (rng.random(600) < 0.3).astype(int)
    score = y + rng.normal(scale=0.8, size=600)
    ci = classification_ci(y, (score > 0.5).astype(int), score, companies, n_boot=100)
    assert set(ci) == {"f1", "roc_auc", "average_precision"}
    assert all(low <= high for low, high in ci.values())


@pytest.mark.parametrize("rounding", [None, 1])
def test_fast_bootstrap_matches_rebuilding_each_resample(rounding):
    """Reweighting sorted rows must give exactly what copying the drawn companies gives."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    from src.evaluation import _company_draws

    rng = np.random.default_rng(2)
    companies = np.repeat([f"C{i}" for i in range(15)], 25)
    y = (rng.random(375) < 0.25).astype(int)
    score = y + rng.normal(scale=0.9, size=375)
    if rounding is not None:
        score = np.round(score, rounding)  # many tied scores, like the industry-rate baseline
    pred = (score > 0.5).astype(int)
    counts, codes = _company_draws(companies, 60, 7)
    rows = [np.flatnonzero(codes == c) for c in range(counts.shape[1])]
    auc, ap = [], []
    for draw in counts.astype(int):
        idx = np.concatenate([np.repeat(rows[c], k) for c, k in enumerate(draw) if k])
        if len(np.unique(y[idx])) == 2:
            auc.append(roc_auc_score(y[idx], score[idx]))
            ap.append(average_precision_score(y[idx], score[idx]))
    ci = classification_ci(y, pred, score, companies, n_boot=60, seed=7)
    assert ci["roc_auc"] == np.percentile(auc, [2.5, 97.5]).tolist()
    assert ci["average_precision"] == np.percentile(ap, [2.5, 97.5]).tolist()


def test_fold_median_threshold_ignores_one_unstable_fold():
    labels = [np.array([0, 0, 1, 1])] * 3
    scores = [np.array([0.1, 0.2, 0.6, 0.7]), np.array([0.1, 0.2, 0.6, 0.7]), np.array([0.6, 0.7, 0.1, 0.2])]
    assert fold_median_threshold(labels, scores) == pytest.approx(0.6)


def test_folds_rotate_so_sizes_stay_balanced():
    panel = pd.DataFrame([{COMPANY_COL: f"{s}{i}", SECTOR_COL: s} for s in "ABCDEF" for i in range(19)])
    sizes = [panel[COMPANY_COL].iloc[val].nunique() for _, val in company_group_splits(panel)]
    assert max(sizes) - min(sizes) <= 1


@pytest.fixture
def tiny_panel():
    rng = np.random.default_rng(3)
    companies = [f"C{i}" for i in range(12)]
    frame = pd.DataFrame({
        COMPANY_COL: np.repeat(companies, 6),
        SECTOR_COL: np.repeat(["Retail"] * 6 + ["Energy"] * 6, 6),
        YEAR_COL: np.tile(np.arange(2019, 2025), len(companies)),
        "Employees": rng.normal(size=72),
    })
    frame[INTENSITY_COL] = np.exp(rng.normal(size=72))
    frame[ANNUAL_INTENSITY_COL] = frame[INTENSITY_COL]
    return frame


def test_one_standard_error_rule_picks_the_simplest_eligible_candidate(tiny_panel):
    report = parameter_search(tiny_panel, REGRESSION_TARGET, FEATURE_SET_OPERATIONAL,
                              DecisionTreeRegressor(random_state=0), {"max_depth": [1, 2, 4, 8]},
                              simpler=lambda p: p["max_depth"]).report
    rows = report["candidates"]
    best = min(rows, key=lambda r: r["rmse_mean"])
    se = best["rmse_std"] / np.sqrt(report["folds"])
    eligible = [r["params"]["max_depth"] for r in rows if r["rmse_mean"] <= best["rmse_mean"] + se]
    assert report["best_params"]["max_depth"] == min(eligible)
    assert report["selection_rule"] == "one standard error"


def test_search_flags_edge_winners_and_honors_custom_scorers(tiny_panel):
    with pytest.warns(UserWarning, match="grid edge"):
        report = parameter_search(tiny_panel, REGRESSION_TARGET, FEATURE_SET_OPERATIONAL,
                                  DecisionTreeRegressor(random_state=0), {"max_depth": [1, 2]}, scoring="r2").report
    assert report["selection_metric"] == "r2"
    best = max(report["candidates"], key=lambda r: r["r2_mean"])
    assert report["best_params"] == best["params"]
    assert report["edge_parameters"] == ["max_depth"]


def test_search_results_do_not_depend_on_the_thread_count(tiny_panel, monkeypatch):
    def run():
        result = parameter_search(tiny_panel, REGRESSION_TARGET, FEATURE_SET_OPERATIONAL,
                                  DecisionTreeRegressor(random_state=0), {"max_depth": [1, 2, 4, 8]},
                                  simpler=lambda p: p["max_depth"])
        return result.report, result.best_summary

    monkeypatch.setattr("src.evaluation.PARALLEL_JOBS", 1)
    one_thread = run()
    monkeypatch.setattr("src.evaluation.PARALLEL_JOBS", 4)
    assert run() == one_thread


def test_export_tables_writes_every_table(tmp_path):
    model = {"metrics": {"train": {"rmse": 1.0}, "test": {"rmse": 2.0},
                         "test_ci95": {"rmse": [1.5, 2.5]}, "cv": {"rmse_mean": 1.8},
                         "test_by_sector": {"Retail": {"rmse": 2.1, "ci95": {"rmse": [1.0, 3.0]}}}}}
    search = {"best_params": {"C": 1.0}, "selection_rule": "one standard error",
              "candidates": [{"params": {"C": 1.0}, "f1_mean": 0.5}, {"params": {"C": 10.0}, "f1_mean": 0.4}]}
    payload = {
        "regression": {"feature_sets": {"operational": {"linear_regression": model, "parameter_searches": {}}}},
        "classification": {"feature_sets": {"operational": {"logistic_regression": model,
                                                            "parameter_searches": {"logistic_regression": search}}}},
        "split_and_balance": {"runs": [{"seed": 42, "regression": {"rmse": 1.0}}]},
        "repeated_splits": {"runs": [{"seed": 42, "model": "x", "r2": 0.5}]},
    }
    export_tables(payload, tmp_path)
    scores = pd.read_csv(tmp_path / "model_scores.csv")
    assert {"rmse_ci_low", "rmse_ci_high"} <= set(scores.columns)
    candidates = pd.read_csv(tmp_path / "tuning_candidates.csv")
    assert candidates["selected"].tolist() == [True, False]
    assert pd.read_csv(tmp_path / "sector_scores.csv")["rmse_ci_high"].iloc[0] == 3.0
    for name in ("split_and_balance.csv", "repeated_splits.csv"):
        assert (tmp_path / name).exists()


def test_environment_metadata_is_serializable():
    meta = environment_metadata()
    json.dumps(meta)
    assert {"python", "numpy", "scikit_learn", "thread_pools"} <= set(meta)
