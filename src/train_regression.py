"""Task A: predict log company-year emissions intensity relative to the company's own sector."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from src.config import (
    COMPANY_COL,
    CONTRAST_SECTORS,
    FEATURE_SET_OPERATIONAL,
    FEATURE_SETS,
    FOREST_MIN_SAMPLES_LEAF,
    FOREST_N_ESTIMATORS,
    FOREST_SAMPLE_FRACTION,
    HGB_PARAM_GRID,
    N_PROBE_FEATURES,
    RANDOM_STATE,
    REGRESSION_TARGET,
    SECTOR_ALPHA_GRID,
    SECTOR_COL,
    TREE_PARAM_GRID,
    TREE_SEARCH_MAX_ROWS,
    YEAR_COL,
    feature_group_of,
)
from src.evaluation import (
    fit_regression_model,
    parameter_search,
    permutation_importance_groups,
    regression_metrics,
)
from src.features import add_probe_features, probe_names
from src.models import GroupMeanRegressor, PerSectorLasso
from src.plots import (
    save_importance_plot,
    save_overfitting_bars,
    save_regression_rmse_bars,
    save_regression_scatter,
)
from src.preprocess import (
    add_sector_relative_targets,
    build_xy,
    feature_columns,
    make_model_pipeline,
    split_feature_types,
)


def _tree_simplicity(params: dict) -> tuple:
    depth = params.get("max_depth") or 10_000
    return depth, -params.get("min_samples_leaf", 0)


def _boosting_simplicity(params: dict) -> tuple:
    return params.get("max_leaf_nodes", 0), -params.get("min_samples_leaf", 0)


@dataclass
class RegressionSpec:
    name: str
    estimator: object
    grid: dict | None = None
    simpler: object = None
    fit_row_cap: int | None = None
    is_baseline: bool = False


def regression_models() -> list[RegressionSpec]:
    return [
        RegressionSpec("baseline_mean", DummyRegressor(strategy="mean"), is_baseline=True),
        RegressionSpec("baseline_industry_mean", GroupMeanRegressor(), is_baseline=True),
        RegressionSpec("linear_regression", LinearRegression()),
        RegressionSpec(
            "decision_tree_limited", DecisionTreeRegressor(random_state=RANDOM_STATE),
            TREE_PARAM_GRID, _tree_simplicity, TREE_SEARCH_MAX_ROWS,
        ),
        RegressionSpec("decision_tree_unlimited", DecisionTreeRegressor(random_state=RANDOM_STATE)),
        RegressionSpec(
            "random_forest",
            RandomForestRegressor(
                n_estimators=FOREST_N_ESTIMATORS,
                max_samples=FOREST_SAMPLE_FRACTION,
                min_samples_leaf=FOREST_MIN_SAMPLES_LEAF,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
        ),
        RegressionSpec(
            "hist_gradient_boosting",
            HistGradientBoostingRegressor(random_state=RANDOM_STATE, early_stopping=False),
            HGB_PARAM_GRID, _boosting_simplicity,
        ),
        RegressionSpec(
            "per_sector_lasso", PerSectorLasso(), {"alpha": SECTOR_ALPHA_GRID},
            lambda params: -params["alpha"],
        ),
    ]


def regression_model_names() -> list[str]:
    return [spec.name for spec in regression_models()]


def _company_year(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Mean of each column per company-year (the target is constant within a company-year)."""
    return frame.groupby([COMPANY_COL, YEAR_COL], sort=True)[columns].mean().reset_index()


def sector_linear_contrast(train_df: pd.DataFrame, test_df: pd.DataFrame, n_boot: int = 200) -> dict:
    """Within-company linear regression for manufacturing and for retail, on company-year means.

    Each company is centered on its own five-year mean, so only year-to-year movement
    is explained. Company age and reporting year are dropped: once centered they are
    the same column, and grid factor moves linearly with year inside each region.
    Coefficient intervals resample whole training companies.
    """
    numeric, _ = split_feature_types(train_df, feature_columns(train_df, FEATURE_SET_OPERATIONAL))
    numeric = [c for c in numeric if c not in ("Company_Age_Years", YEAR_COL, "Is_Weekend", "Season_Sin", "Season_Cos")]
    rng = np.random.default_rng(RANDOM_STATE)
    results: dict = {}
    for sector in CONTRAST_SECTORS:
        tr = train_df[train_df[SECTOR_COL] == sector]
        te = test_df[test_df[SECTOR_COL] == sector]
        if tr.empty or te.empty or tr[COMPANY_COL].nunique() < 2:
            results[sector] = {"skipped": True}
            continue

        def centered(frame):
            yearly = _company_year(frame, [*numeric, REGRESSION_TARGET])
            values = yearly[[*numeric, REGRESSION_TARGET]]
            return yearly[COMPANY_COL], values - values.groupby(yearly[COMPANY_COL]).transform("mean")

        tr_ids, tr_d = centered(tr)
        _, te_d = centered(te)
        varying = [c for c in numeric if tr_d[c].std() > 1e-8]
        if not varying:
            results[sector] = {"skipped": True, "reason": "No within-company variation."}
            continue

        def fit(frame, columns=varying):
            scaler = StandardScaler().fit(frame[columns])
            model = LinearRegression(fit_intercept=False).fit(scaler.transform(frame[columns]), frame[REGRESSION_TARGET])
            return scaler, model

        scaler, model = fit(tr_d)
        ids = tr_ids.to_numpy()
        companies = np.unique(ids)
        draws = []
        for _ in range(n_boot):
            pick = rng.choice(companies, len(companies))
            idx = np.concatenate([np.flatnonzero(ids == c) for c in pick])
            draws.append(fit(tr_d.iloc[idx])[1].coef_)
        low, high = np.percentile(np.array(draws), [2.5, 97.5], axis=0)
        order = np.argsort(-np.abs(model.coef_))
        train_metrics = regression_metrics(tr_d[REGRESSION_TARGET], model.predict(scaler.transform(tr_d[varying])))
        results[sector] = {
            "unit": "company-year deviation from the company's own mean",
            "n_train_company_years": int(len(tr_d)),
            "n_test_company_years": int(len(te_d)),
            "n_features": len(varying),
            "within_company_train": train_metrics,
            "within_company_test": regression_metrics(
                te_d[REGRESSION_TARGET].to_numpy(), model.predict(scaler.transform(te_d[varying]))
            ),
            "coefficients": [
                {"feature": varying[i], "coefficient": float(model.coef_[i]),
                 "ci95": [float(low[i]), float(high[i])],
                 "ci_excludes_zero": bool(low[i] > 0 or high[i] < 0)}
                for i in order
            ],
        }
        top = results[sector]["coefficients"][:12]
        save_importance_plot(
            [(row["feature"], row["coefficient"]) for row in top],
            f"Within-company coefficients — {sector}",
            "Log intensity change per within-company standard deviation",
            f"feature_weights_{sector.lower().replace(' ', '_')}.png",
            errors=[row["ci95"] for row in top],
        )
    return results


def probe_importance(train_df, test_df, estimator, target, feature_set, scoring, filename, title):
    """Permutation importance of single columns next to random company-constant probes."""
    probes = tuple(probe_names(N_PROBE_FEATURES))
    tr = add_probe_features(train_df, N_PROBE_FEATURES, RANDOM_STATE)
    te = add_probe_features(test_df, N_PROBE_FEATURES, RANDOM_STATE)
    X_tr, y_tr = build_xy(tr, target, feature_set, probes)
    X_te, y_te = build_xy(te, target, feature_set, probes)
    pipe = make_model_pipeline(tr, feature_set, estimator, probes).fit(X_tr, y_tr)
    rows = permutation_importance_groups(pipe, X_te, y_te, scoring, {c: [c] for c in X_te.columns})
    probe_max = max(row["importance"] for row in rows if row["feature"] in probes)
    for row in rows:
        row["beats_every_probe"] = bool(row["importance"] > probe_max)
    shown = rows[:15]
    save_importance_plot(
        [(row["feature"], row["importance"]) for row in shown], title,
        "Decrease in held-out score after shuffling (dashed line: best random probe)", filename,
        reference=probe_max, errors=[row["std"] for row in shown],
    )
    return {"probe_max_importance": probe_max, "columns": rows}


def group_importance(pipe, test_df, target, feature_set, scoring):
    """Shuffle each feature family together, inside each sector."""
    X_te, y_te = build_xy(test_df, target, feature_set)
    group_of = feature_group_of()
    groups: dict[str, list[str]] = {}
    for column in X_te.columns:
        if column in (SECTOR_COL,):
            continue
        groups.setdefault(group_of.get(column, "other"), []).append(column)
    return permutation_importance_groups(pipe, X_te, y_te, scoring, groups, within=test_df[SECTOR_COL])


def run_all_feature_sets(
    train_df: pd.DataFrame, test_df: pd.DataFrame, *, feature_sets=FEATURE_SETS, model=None
) -> dict:
    if model is not None and model not in regression_model_names():
        raise ValueError(f"Unknown regression model {model!r}")
    train_df, test_df = add_sector_relative_targets(train_df, test_df)
    all_results: dict = {}

    for feature_set in feature_sets:
        models: dict = {}
        pipes: dict = {}
        predictions: dict = {}
        searches: dict = {}
        for spec in regression_models():
            if model is not None and spec.name != model:
                continue
            cv_summary = None
            if spec.grid is not None:
                search = parameter_search(train_df, REGRESSION_TARGET, feature_set, spec.estimator,
                                          spec.grid, spec.fit_row_cap, simpler=spec.simpler)
                searches[spec.name] = search.report
                spec.estimator.set_params(**search.report["best_params"])
                cv_summary = {**search.best_summary, "source": "parameter search folds",
                              "fit_row_cap": spec.fit_row_cap}
            pipes[spec.name], metrics, predictions[spec.name] = fit_regression_model(
                train_df, test_df, spec.estimator, feature_set, cv_summary
            )
            models[spec.name] = {
                "model": spec.name,
                "target": REGRESSION_TARGET,
                "feature_set": feature_set,
                "metrics": metrics,
            }

        _, y_test = build_xy(test_df, REGRESSION_TARGET, feature_set)
        if model is None:
            save_regression_rmse_bars(models, feature_set)
            save_overfitting_bars(models["decision_tree_limited"]["metrics"],
                                  models["decision_tree_unlimited"]["metrics"], feature_set)
        for name, short in (("linear_regression", "linear"), ("decision_tree_limited", "tree"),
                            ("per_sector_lasso", "per_sector")):
            if name in predictions:
                save_regression_scatter(y_test, predictions[name], f"{name} ({feature_set})",
                                        f"regression_scatter_{short}_{feature_set}.png")

        probes, groups, best_name = {}, [], None
        candidates = {n: m for n, m in models.items() if not n.startswith("baseline")}
        if candidates:
            best_name = min(candidates, key=lambda n: candidates[n]["metrics"]["cv"].get("rmse_mean") or np.inf)
            groups = group_importance(pipes[best_name], test_df, REGRESSION_TARGET, feature_set, "r2")
            save_importance_plot([(row["feature"], row["importance"]) for row in groups],
                                 f"Feature families, {best_name} ({feature_set})",
                                 "Decrease in held-out R² after shuffling the family within sector",
                                 f"feature_group_importance_regression_{feature_set}.png",
                                 errors=[row["std"] for row in groups])
        if "decision_tree_limited" in models:
            tree = DecisionTreeRegressor(random_state=RANDOM_STATE, **searches["decision_tree_limited"]["best_params"])
            probes = probe_importance(train_df, test_df, tree, REGRESSION_TARGET, feature_set, "r2",
                                      f"feature_importance_decision_tree_limited_{feature_set}.png",
                                      f"Tuned tree with random probes ({feature_set})")

        all_results[feature_set] = {
            **models,
            "parameter_searches": searches,
            "best_model_by_cv": best_name,
            "feature_group_importance": groups,
            "tree_probe_importance": probes,
        }

    return {
        "task": "regression",
        "n_train_rows": len(train_df),
        "n_test_rows": len(test_df),
        "n_train_companies": int(train_df[COMPANY_COL].nunique()),
        "n_test_companies": int(test_df[COMPANY_COL].nunique()),
        "feature_sets": all_results,
        **({"sector_linear_contrast": sector_linear_contrast(train_df, test_df)} if model is None else {}),
    }
