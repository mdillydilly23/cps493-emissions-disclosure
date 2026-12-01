"""Task A: predict log emissions intensity relative to a company's own sector."""

from __future__ import annotations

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
    RANDOM_STATE,
    REGRESSION_TARGET,
    SECTOR_COL,
)
from src.evaluation import (
    fit_regression_model,
    permutation_importances,
    regression_metrics,
    tune_tree,
)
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
    split_feature_types,
)


def regression_models(tree_params: dict) -> dict:
    return {
        "baseline_mean": DummyRegressor(strategy="mean"),
        "linear_regression": LinearRegression(),
        "decision_tree_limited": DecisionTreeRegressor(
            random_state=RANDOM_STATE, **tree_params
        ),
        "decision_tree_unlimited": DecisionTreeRegressor(random_state=RANDOM_STATE),
        "random_forest": RandomForestRegressor(
            n_estimators=FOREST_N_ESTIMATORS,
            min_samples_leaf=FOREST_MIN_SAMPLES_LEAF,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "hist_gradient_boosting": HistGradientBoostingRegressor(
            random_state=RANDOM_STATE
        ),
    }


def sector_linear_contrast(train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict:
    """Within-company linear regression for manufacturing and for retail.

    Columns that do not move inside a company (a target flag, a board indicator)
    are dropped. The fit uses the year-to-year change, so a mill's fuel and
    efficiency are not asked to explain a retailer's electricity.
    """
    numeric, _ = split_feature_types(
        train_df, feature_columns(train_df, FEATURE_SET_OPERATIONAL)
    )
    results: dict = {}
    for sector in CONTRAST_SECTORS:
        tr = train_df[train_df[SECTOR_COL] == sector]
        te = test_df[test_df[SECTOR_COL] == sector]
        if tr.empty or te.empty or tr[COMPANY_COL].nunique() < 2:
            results[sector] = {"skipped": True}
            continue

        def _within(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
            out = frame.copy()
            for column in columns:
                out[column] = out[column] - out.groupby(COMPANY_COL)[column].transform("mean")
            out[REGRESSION_TARGET] = out[REGRESSION_TARGET] - out.groupby(COMPANY_COL)[
                REGRESSION_TARGET
            ].transform("mean")
            return out

        varying = [
            column
            for column in numeric
            if float((tr[column] - tr.groupby(COMPANY_COL)[column].transform("mean")).std())
            > 1e-8
        ]
        tr_d = _within(tr, varying)
        te_d = _within(te, varying)
        scaler = StandardScaler()
        x_train = scaler.fit_transform(tr_d[varying])
        x_test = scaler.transform(te_d[varying])
        model = LinearRegression(fit_intercept=False).fit(x_train, tr_d[REGRESSION_TARGET])
        order = np.argsort(-np.abs(model.coef_))
        results[sector] = {
            "n_train_rows": int(len(tr)),
            "n_test_rows": int(len(te)),
            "n_features": len(varying),
            "within_company_r2_train": float(model.score(x_train, tr_d[REGRESSION_TARGET])),
            "within_company_test": regression_metrics(
                te_d[REGRESSION_TARGET].to_numpy(), model.predict(x_test)
            ),
            "coefficients": [
                {"feature": varying[i], "coefficient": float(model.coef_[i])} for i in order[:12]
            ],
        }
    return results


def run_all_feature_sets(train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict:
    train_df, test_df = add_sector_relative_targets(train_df, test_df)
    all_results: dict = {}

    for feature_set in FEATURE_SETS:
        tree_params = tune_tree(
            train_df,
            REGRESSION_TARGET,
            feature_set,
            DecisionTreeRegressor(random_state=RANDOM_STATE),
            scoring="neg_root_mean_squared_error",
        )
        models: dict = {}
        pipes: dict = {}
        for name, estimator in regression_models(tree_params).items():
            pipes[name], metrics = fit_regression_model(
                train_df, test_df, estimator, feature_set
            )
            models[name] = {
                "model": name,
                "target": REGRESSION_TARGET,
                "feature_set": feature_set,
                "metrics": metrics,
            }

        save_regression_rmse_bars(models, feature_set)

        X_test, y_test = build_xy(test_df, REGRESSION_TARGET, feature_set)
        save_regression_scatter(
            y_test,
            pipes["linear_regression"].predict(X_test),
            f"Linear regression — test ({feature_set})",
            f"regression_scatter_linear_{feature_set}.png",
        )
        save_regression_scatter(
            y_test,
            pipes["decision_tree_limited"].predict(X_test),
            f"Tuned tree — test ({feature_set})",
            f"regression_scatter_tree_{feature_set}.png",
        )
        save_overfitting_bars(
            models["decision_tree_limited"]["metrics"],
            models["decision_tree_unlimited"]["metrics"],
            feature_set,
        )

        importance = permutation_importances(
            pipes["decision_tree_limited"], X_test, y_test, scoring="r2"
        )
        save_importance_plot(
            importance,
            f"Tuned tree — permutation importance on test ({feature_set})",
            "Drop in test R² when the column is shuffled",
            f"feature_importance_decision_tree_limited_{feature_set}.png",
        )

        all_results[feature_set] = {
            **models,
            "tree_best_params": tree_params,
            "top_feature_importance": importance[:10],
        }

    return {
        "task": "regression",
        "n_train_rows": len(train_df),
        "n_test_rows": len(test_df),
        "n_train_companies": int(train_df[COMPANY_COL].nunique()),
        "n_test_companies": int(test_df[COMPANY_COL].nunique()),
        "feature_sets": all_results,
        "sector_linear_contrast": sector_linear_contrast(train_df, test_df),
    }
