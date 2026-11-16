"""Metrics, grouped cross-validation, tuning, and model fitting shared by both tasks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, GroupKFold, cross_val_score
from sklearn.pipeline import Pipeline

from src.config import (
    CLASSIFICATION_TARGET,
    COMPANY_COL,
    COST_FN_WEIGHT,
    COST_FP_WEIGHT,
    CV_FOLDS,
    PERMUTATION_REPEATS,
    RANDOM_STATE,
    REGRESSION_TARGET,
    TREE_PARAM_GRID,
)
from src.preprocess import (
    apply_high_emitter_labels,
    build_xy,
    high_emitter_threshold,
    make_model_pipeline,
)

# ---------------------------------------------------------------- metrics


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def classification_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray | None
) -> dict[str, float | None]:
    out: dict[str, float | None] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": None,
    }
    if y_score is not None and len(np.unique(y_true)) > 1:
        out["roc_auc"] = float(roc_auc_score(y_true, y_score))
    return out


def illustrative_cost(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Weighted error count: a missed high-emitter day costs more than a false alarm."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "false_negatives": float(fn),
        "false_positives": float(fp),
        "true_positives": float(tp),
        "true_negatives": float(tn),
        "illustrative_cost": float(COST_FN_WEIGHT * fn + COST_FP_WEIGHT * fp),
        "fn_weight": float(COST_FN_WEIGHT),
        "fp_weight": float(COST_FP_WEIGHT),
    }


def cost_minimizing_threshold(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Score cutoff with the lowest illustrative cost (predict 1 when score >= cutoff)."""
    candidates = np.unique(np.quantile(y_score, np.linspace(0, 1, 201)))
    positives = y_true == 1
    costs = [
        COST_FN_WEIGHT * np.sum(positives & (y_score < t))
        + COST_FP_WEIGHT * np.sum(~positives & (y_score >= t))
        for t in candidates
    ]
    return float(candidates[int(np.argmin(costs))])


# ---------------------------------------------------------------- cross-validation


def _group_kfold(groups: np.ndarray) -> GroupKFold | None:
    n_splits = min(CV_FOLDS, len(np.unique(groups)))
    return GroupKFold(n_splits=n_splits) if n_splits >= 2 else None


def grouped_regression_cv(
    train_df: pd.DataFrame, estimator, feature_set: str
) -> dict[str, float]:
    groups = train_df[COMPANY_COL].to_numpy()
    cv = _group_kfold(groups)
    if cv is None:
        return {"rmse_mean": float("nan"), "rmse_std": float("nan")}
    X, y = build_xy(train_df, REGRESSION_TARGET, feature_set)
    pipe = make_model_pipeline(train_df, feature_set, estimator)
    scores = -cross_val_score(
        pipe, X, y, groups=groups, cv=cv, scoring="neg_root_mean_squared_error"
    )
    return {"rmse_mean": float(scores.mean()), "rmse_std": float(scores.std())}


def grouped_classification_cv(
    train_df: pd.DataFrame,
    estimator,
    feature_set: str,
    use_decision_function: bool = False,
    max_rows: int | None = None,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Grouped CV for the high-emitter task.

    The label threshold is recomputed from each fold's training part, so validation
    companies never influence their own labels. Returns the F1 summary plus the
    out-of-fold labels and scores (used to tune the decision threshold).
    """
    summary: dict[str, Any] = {"f1_mean": float("nan"), "f1_std": float("nan")}
    if max_rows is not None and len(train_df) > max_rows:
        train_df = train_df.sample(max_rows, random_state=RANDOM_STATE)
        summary["cv_rows_subsampled"] = max_rows

    groups = train_df[COMPANY_COL].to_numpy()
    cv = _group_kfold(groups)
    if cv is None:
        return summary, np.array([]), np.array([])

    pipe = make_model_pipeline(train_df, feature_set, estimator)
    f1_scores: list[float] = []
    oof_true: list[np.ndarray] = []
    oof_score: list[np.ndarray] = []
    for train_idx, val_idx in cv.split(train_df, groups=groups):
        fold_train_raw = train_df.iloc[train_idx]
        threshold = high_emitter_threshold(fold_train_raw[REGRESSION_TARGET])
        fold_train = apply_high_emitter_labels(fold_train_raw, threshold)
        fold_val = apply_high_emitter_labels(train_df.iloc[val_idx], threshold)

        X_tr, y_tr = build_xy(fold_train, CLASSIFICATION_TARGET, feature_set)
        X_va, y_va = build_xy(fold_val, CLASSIFICATION_TARGET, feature_set)
        model = clone(pipe).fit(X_tr, y_tr)
        f1_scores.append(f1_score(y_va, model.predict(X_va), zero_division=0))
        score = positive_scores(model, X_va, use_decision_function)
        if score is not None:
            oof_true.append(y_va)
            oof_score.append(score)

    summary["f1_mean"] = float(np.mean(f1_scores))
    summary["f1_std"] = float(np.std(f1_scores))
    if not oof_score:
        return summary, np.array([]), np.array([])
    return summary, np.concatenate(oof_true), np.concatenate(oof_score)


# ---------------------------------------------------------------- tuning


def tune_tree(
    train_df: pd.DataFrame,
    target: str,
    feature_set: str,
    estimator,
    scoring: str,
) -> dict[str, Any]:
    """Pick tree depth / leaf size by grouped CV on the training companies.

    For classification the labels come from the full-training threshold rather than
    per-fold thresholds; that only affects which grid point wins, not any reported
    test metric.
    """
    groups = train_df[COMPANY_COL].to_numpy()
    cv = _group_kfold(groups)
    if cv is None:
        return {}
    X, y = build_xy(train_df, target, feature_set)
    search = GridSearchCV(
        make_model_pipeline(train_df, feature_set, estimator),
        {f"model__{name}": values for name, values in TREE_PARAM_GRID.items()},
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
    )
    search.fit(X, y, groups=groups)
    return {k.removeprefix("model__"): v for k, v in search.best_params_.items()}


# ---------------------------------------------------------------- fitting


def fit_regression_model(
    train_df: pd.DataFrame, test_df: pd.DataFrame, estimator, feature_set: str
) -> tuple[Pipeline, dict[str, Any]]:
    X_train, y_train = build_xy(train_df, REGRESSION_TARGET, feature_set)
    X_test, y_test = build_xy(test_df, REGRESSION_TARGET, feature_set)
    pipe = make_model_pipeline(train_df, feature_set, estimator).fit(X_train, y_train)

    metrics: dict[str, Any] = {
        "train": regression_metrics(y_train, pipe.predict(X_train)),
        "test": regression_metrics(y_test, pipe.predict(X_test)),
        "cv": grouped_regression_cv(train_df, estimator, feature_set),
    }
    return pipe, metrics


@dataclass
class ClassificationFit:
    pipe: Pipeline
    metrics: dict[str, Any]
    y_test: np.ndarray
    pred_test: np.ndarray
    score_test: np.ndarray | None
    cost_default: dict[str, float]
    cost_tuned: dict[str, float] | None


def fit_classification_model(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    estimator,
    feature_set: str,
    use_decision_function: bool = False,
    cv_max_rows: int | None = None,
    tune_threshold: bool = True,
) -> ClassificationFit:
    """Fit on labeled training companies and evaluate on labeled held-out companies.

    Both frames must already carry High_Emitter_Flag (see add_high_emitter_labels).
    """
    X_train, y_train = build_xy(train_df, CLASSIFICATION_TARGET, feature_set)
    X_test, y_test = build_xy(test_df, CLASSIFICATION_TARGET, feature_set)
    pipe = make_model_pipeline(train_df, feature_set, estimator).fit(X_train, y_train)

    pred_test = pipe.predict(X_test)
    score_test = positive_scores(pipe, X_test, use_decision_function)
    cv_summary, oof_true, oof_score = grouped_classification_cv(
        train_df, estimator, feature_set, use_decision_function, cv_max_rows
    )
    metrics: dict[str, Any] = {
        "train": classification_metrics(
            y_train,
            pipe.predict(X_train),
            positive_scores(pipe, X_train, use_decision_function),
        ),
        "test": classification_metrics(y_test, pred_test, score_test),
        "cv": cv_summary,
    }

    cost_tuned = None
    if tune_threshold and score_test is not None and len(oof_score):
        # Threshold chosen on out-of-fold training scores, then applied once to test.
        cutoff = cost_minimizing_threshold(oof_true, oof_score)
        tuned_pred = (score_test >= cutoff).astype(int)
        cost_tuned = {"threshold": cutoff, **illustrative_cost(y_test, tuned_pred)}

    return ClassificationFit(
        pipe=pipe,
        metrics=metrics,
        y_test=y_test,
        pred_test=pred_test,
        score_test=score_test,
        cost_default=illustrative_cost(y_test, pred_test),
        cost_tuned=cost_tuned,
    )


def positive_scores(
    pipe: Pipeline, X: pd.DataFrame, use_decision_function: bool
) -> np.ndarray | None:
    model = pipe.named_steps["model"]
    if use_decision_function and hasattr(model, "decision_function"):
        return pipe.decision_function(X)
    if hasattr(model, "predict_proba"):
        return pipe.predict_proba(X)[:, 1]
    return None


def permutation_importances(
    pipe: Pipeline, X: pd.DataFrame, y: np.ndarray, scoring: str, top: int = 15
) -> list[tuple[str, float]]:
    """Drop in held-out score when one input column is shuffled (largest first)."""
    result = permutation_importance(
        pipe,
        X,
        y,
        scoring=scoring,
        n_repeats=PERMUTATION_REPEATS,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    pairs = sorted(
        zip(X.columns, result.importances_mean), key=lambda p: p[1], reverse=True
    )
    return [(name, float(value)) for name, value in pairs[:top]]
