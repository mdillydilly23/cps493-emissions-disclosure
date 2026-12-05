"""Task B: flag company-years that are high emitters inside their own sector."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC, LinearSVC
from sklearn.tree import DecisionTreeClassifier

from src.config import (
    C_GRID,
    CLASSIFICATION_TARGET,
    FEATURE_SETS,
    FOREST_MIN_SAMPLES_LEAF,
    FOREST_N_ESTIMATORS,
    FOREST_SAMPLE_FRACTION,
    HGB_PARAM_GRID,
    RANDOM_STATE,
    RBF_PARAM_GRID,
    SECTOR_C_GRID,
    SVM_CV_MAX_ROWS,
    TREE_PARAM_GRID,
    TREE_SEARCH_MAX_ROWS,
)
from src.evaluation import fit_classification_model, parameter_search
from src.models import GroupRateClassifier, PerSectorLogistic
from src.plots import save_confusion_matrix_plot, save_importance_plot, save_roc_overlay
from src.preprocess import add_sector_relative_targets
from src.train_regression import _boosting_simplicity, _tree_simplicity, group_importance, probe_importance


@dataclass
class ModelSpec:
    name: str
    estimator: object
    use_decision_function: bool = False
    cv_max_rows: int | None = None
    is_baseline: bool = False
    search_grid: dict | None = None
    simpler: object = None
    search_max_rows: int | None = None

    def search(self, train, feature_set):
        cap = self.search_max_rows if self.search_max_rows is not None else self.cv_max_rows
        return parameter_search(train, CLASSIFICATION_TARGET, feature_set, self.estimator,
                                self.search_grid, cap, simpler=self.simpler,
                                use_decision_function=self.use_decision_function)


def _by_c(params: dict) -> tuple:
    return (params["C"],)


def classification_models() -> list[ModelSpec]:
    balanced = {"class_weight": "balanced", "random_state": RANDOM_STATE}
    return [
        ModelSpec("baseline_stratified", DummyClassifier(strategy="stratified", random_state=RANDOM_STATE),
                  is_baseline=True),
        ModelSpec("baseline_industry_rate", GroupRateClassifier(), is_baseline=True),
        ModelSpec("logistic_regression", LogisticRegression(max_iter=2000, **balanced),
                  search_grid={"C": C_GRID}, simpler=_by_c),
        ModelSpec("linear_svc", LinearSVC(max_iter=20000, **balanced), use_decision_function=True,
                  search_grid={"C": C_GRID}, simpler=_by_c),
        ModelSpec("rbf_svc", SVC(kernel="rbf", **balanced), use_decision_function=True,
                  cv_max_rows=SVM_CV_MAX_ROWS, search_grid=RBF_PARAM_GRID,
                  simpler=lambda p: (p["gamma"], p["C"])),
        ModelSpec("decision_tree_classifier", DecisionTreeClassifier(**balanced),
                  search_grid=TREE_PARAM_GRID, simpler=_tree_simplicity,
                  search_max_rows=TREE_SEARCH_MAX_ROWS),
        ModelSpec(
            "random_forest_classifier",
            RandomForestClassifier(
                n_estimators=FOREST_N_ESTIMATORS,
                max_samples=FOREST_SAMPLE_FRACTION,
                min_samples_leaf=FOREST_MIN_SAMPLES_LEAF,
                n_jobs=-1,
                class_weight="balanced_subsample",
                random_state=RANDOM_STATE,
            ),
        ),
        ModelSpec(
            "hist_gradient_boosting_classifier",
            HistGradientBoostingClassifier(early_stopping=False, **balanced),
            search_grid=HGB_PARAM_GRID, simpler=_boosting_simplicity,
        ),
        ModelSpec("per_sector_logistic", PerSectorLogistic(), search_grid={"C": SECTOR_C_GRID},
                  simpler=_by_c),
    ]


def classification_model_names() -> list[str]:
    return [spec.name for spec in classification_models()]


def run_all_feature_sets(
    train_df: pd.DataFrame, test_df: pd.DataFrame, *, feature_sets=FEATURE_SETS, model=None
) -> dict:
    if model is not None and model not in classification_model_names():
        raise ValueError(f"Unknown classification model {model!r}")
    train_l, test_l = add_sector_relative_targets(train_df, test_df)
    all_results: dict = {}

    for feature_set in feature_sets:
        searches: dict = {}
        models: dict = {}
        fits: dict = {}
        roc_curves: list = []

        for spec in classification_models():
            if model is not None and model != spec.name:
                continue
            cv = None
            if spec.search_grid is not None:
                search = spec.search(train_l, feature_set)
                searches[spec.name] = search.report
                spec.estimator.set_params(**search.report["best_params"])
                cv = search.cv
                if cv is not None:
                    cv.summary = {**cv.summary, "source": "parameter search folds",
                                  "fit_row_cap": spec.search_max_rows or spec.cv_max_rows}
            fit = fit_classification_model(
                train_l, test_l, spec.estimator, feature_set,
                use_decision_function=spec.use_decision_function,
                cv_max_rows=spec.cv_max_rows,
                tune_threshold=not spec.is_baseline,
                cv=cv,
            )
            fits[spec.name] = fit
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
            save_confusion_matrix_plot(fit.y_test, fit.pred_test, f"{spec.name} — test ({feature_set})",
                                       f"classification_cm_{spec.name}_{feature_set}.png")
            if fit.score_test is not None:
                roc_curves.append((spec.name, fit.y_test, fit.score_test))

        if model is None:
            save_roc_overlay(roc_curves, feature_set)

        probes, groups, best_name = {}, [], None
        candidates = {n: m for n, m in models.items() if not n.startswith("baseline")}
        if candidates:
            best_name = max(candidates, key=lambda n: candidates[n]["metrics"]["cv"].get("average_precision_mean") or -np.inf)
            groups = group_importance(fits[best_name].pipe, test_l, CLASSIFICATION_TARGET, feature_set,
                                      "average_precision")
            save_importance_plot([(row["feature"], row["importance"]) for row in groups],
                                 f"Feature families, {best_name} ({feature_set})",
                                 "Decrease in held-out average precision after shuffling within sector",
                                 f"feature_group_importance_classification_{feature_set}.png",
                                 errors=[row["std"] for row in groups])
        if "decision_tree_classifier" in models:
            tree = DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_STATE,
                                          **searches["decision_tree_classifier"]["best_params"])
            probes = probe_importance(train_l, test_l, tree, CLASSIFICATION_TARGET, feature_set,
                                      "average_precision",
                                      f"feature_importance_decision_tree_classifier_{feature_set}.png",
                                      f"Tuned tree with random probes ({feature_set})")

        all_results[feature_set] = {
            **models,
            "parameter_searches": searches,
            "best_model_by_cv": best_name,
            "feature_group_importance": groups,
            "tree_probe_importance": probes,
        }

    return {
        "task": "classification",
        "positive_rate_train": float(train_l[CLASSIFICATION_TARGET].mean()),
        "positive_rate_test": float(test_l[CLASSIFICATION_TARGET].mean()),
        "feature_sets": all_results,
    }
