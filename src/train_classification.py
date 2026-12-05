"""Task B: flag company-days that are high emitters inside their own sector."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC, LinearSVC
from sklearn.tree import DecisionTreeClassifier

from src.config import (
    CLASSIFICATION_TARGET,
    C_GRID,
    FEATURE_SETS,
    FOREST_MIN_SAMPLES_LEAF,
    FOREST_SAMPLE_FRACTION,
    TREE_PARAM_GRID,
    TREE_SEARCH_MAX_ROWS,
    FOREST_N_ESTIMATORS,
    RANDOM_STATE,
    SVM_CV_MAX_ROWS,
)
from src.evaluation import fit_classification_model, permutation_importances, parameter_search
from src.plots import save_confusion_matrix_plot, save_importance_plot, save_roc_overlay
from src.preprocess import add_sector_relative_targets, build_xy


@dataclass
class ModelSpec:
    name: str
    estimator: object
    use_decision_function: bool = False
    cv_max_rows: int | None = None
    is_baseline: bool = False
    search_grid: dict | None = None

    def search(self, train, feature_set):
        cap = TREE_SEARCH_MAX_ROWS if self.name == "decision_tree_classifier" else self.cv_max_rows
        return parameter_search(train, CLASSIFICATION_TARGET, feature_set,
                                self.estimator, self.search_grid, cap)


def classification_models(tree_params: dict) -> list[ModelSpec]:
    balanced = {"class_weight": "balanced", "random_state": RANDOM_STATE}
    regularization = {"C": C_GRID}
    return [
        ModelSpec(
            "baseline_stratified",
            DummyClassifier(strategy="stratified", random_state=RANDOM_STATE),
            is_baseline=True,
        ),
        ModelSpec("logistic_regression", LogisticRegression(max_iter=2000, **balanced),
                  search_grid=regularization),
        ModelSpec(
            "linear_svc", LinearSVC(max_iter=3000, **balanced), use_decision_function=True,
            search_grid=regularization
        ),
        ModelSpec(
            "rbf_svc",
            SVC(kernel="rbf", **balanced),
            use_decision_function=True,
            cv_max_rows=SVM_CV_MAX_ROWS, search_grid=regularization,
        ),
        ModelSpec(
            "decision_tree_classifier", DecisionTreeClassifier(**tree_params, **balanced),
            search_grid=TREE_PARAM_GRID,
        ),
        ModelSpec(
            "random_forest_classifier",
            RandomForestClassifier(
                n_estimators=FOREST_N_ESTIMATORS,
                max_samples=FOREST_SAMPLE_FRACTION,
                min_samples_leaf=FOREST_MIN_SAMPLES_LEAF,
                n_jobs=-1,
                **balanced,
            ),
        ),
        ModelSpec(
            "hist_gradient_boosting_classifier",
            HistGradientBoostingClassifier(**balanced),
        ),
    ]


def run_all_feature_sets(
    train_df: pd.DataFrame, test_df: pd.DataFrame, *, feature_sets=FEATURE_SETS, model=None
) -> dict:
    if model is not None and model not in {spec.name for spec in classification_models({})}:
        raise ValueError(f"Unknown classification model {model!r}")
    train_l, test_l = add_sector_relative_targets(train_df, test_df)
    all_results: dict = {}

    for feature_set in feature_sets:
        searches = {}
        tree_params = {}
        models: dict = {}
        roc_curves: list = []
        importance: list = []

        for spec in classification_models(tree_params):
            if model is not None and model != spec.name:
                continue
            if spec.search_grid is not None:
                search = spec.search(train_l, feature_set)
                searches[spec.name] = search
                spec.estimator.set_params(**search["best_params"])
                if spec.name == "decision_tree_classifier":
                    tree_params = search["best_params"]
            fit = fit_classification_model(
                train_l,
                test_l,
                spec.estimator,
                feature_set,
                use_decision_function=spec.use_decision_function,
                cv_max_rows=spec.cv_max_rows,
                tune_threshold=not spec.is_baseline,
            )
            models[spec.name] = {
                "model": spec.name,
                "target": CLASSIFICATION_TARGET,
                "feature_set": feature_set,
                "metrics": fit.metrics,
                "illustrative_cost_test": fit.cost_default,
                "cost_tuned_threshold_test": fit.cost_tuned,
            }
            if spec.name == "logistic_regression":
                prep = fit.pipe.named_steps["prep"]
                names = prep.get_feature_names_out()
                coefs = fit.pipe.named_steps["model"].coef_[0]
                weights = sorted(((name.removeprefix("num__"), float(value))
                                  for name, value in zip(names, coefs) if name.startswith("num__")),
                                 key=lambda pair: abs(pair[1]), reverse=True)
                models[spec.name]["standardized_numeric_coefficients"] = dict(weights)
                save_importance_plot(weights[:15], f"Logistic regression ({feature_set})",
                                     "Change in fitted log odds per training standard deviation",
                                     f"feature_weights_logistic_{feature_set}.png")
            if spec.is_baseline:
                continue

            save_confusion_matrix_plot(
                fit.y_test,
                fit.pred_test,
                f"{spec.name} — test ({feature_set})",
                f"classification_cm_{spec.name}_{feature_set}.png",
            )
            if fit.score_test is not None:
                roc_curves.append((spec.name, fit.y_test, fit.score_test))

            if spec.name == "decision_tree_classifier":
                X_test, y_test = build_xy(test_l, CLASSIFICATION_TARGET, feature_set)
                importance = permutation_importances(
                    fit.pipe, X_test, y_test, scoring="f1"
                )
                save_importance_plot(
                    importance,
                    f"Tuned tree — permutation importance on test ({feature_set})",
                    "Drop in test F1 when the column is shuffled",
                    f"feature_importance_decision_tree_classifier_{feature_set}.png",
                )

        if model is None:
            save_roc_overlay(roc_curves, feature_set)
        all_results[feature_set] = {
            **models,
            "tree_best_params": tree_params,
            "parameter_searches": searches,
            "top_feature_importance": importance[:10],
        }

    return {
        "task": "classification",
        "positive_rate_train": float(train_l[CLASSIFICATION_TARGET].mean()),
        "positive_rate_test": float(test_l[CLASSIFICATION_TARGET].mean()),
        "feature_sets": all_results,
    }
