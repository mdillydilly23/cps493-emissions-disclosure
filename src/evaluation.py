"""Metrics, grouped cross-validation, tuning, and model fitting shared by both tasks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    get_scorer,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import ParameterGrid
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
    SECTOR_COL,
    TREE_PARAM_GRID,
    TREE_SEARCH_MAX_ROWS,
)
from src.preprocess import (
    add_sector_relative_targets,
    build_xy,
    make_model_pipeline,
)

# ---------------------------------------------------------------- metrics


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float | None]:
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)) if len(y_true) > 1 else None,
    }


def classification_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray | None
) -> dict[str, float | None]:
    out: dict[str, float | None] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "roc_auc": None,
    }
    if y_score is not None and len(np.unique(y_true)) > 1:
        out["roc_auc"] = float(roc_auc_score(y_true, y_score))
    return out


def illustrative_cost(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Weighted error count: a missed high-emitter company-day costs more than a false alarm."""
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
    scores = np.asarray(y_score)
    labels = np.asarray(y_true)
    if scores.ndim != 1 or scores.shape != labels.shape:
        raise ValueError("Threshold selection requires matching one-dimensional labels and scores.")
    if not scores.size or not np.isfinite(scores).all():
        raise ValueError("Threshold selection requires nonempty, finite scores.")

    order = np.argsort(scores)
    scores = scores[order]
    positives = labels[order] == 1
    # Start by predicting every row positive and track the cost as rows turn negative.
    cost_changes = np.where(positives, COST_FN_WEIGHT, -COST_FP_WEIGHT)
    costs = np.r_[0, np.cumsum(cost_changes)]
    # Tied scores switch together. The last candidate predicts no positives.
    boundaries = np.r_[0, np.flatnonzero(scores[1:] != scores[:-1]) + 1, len(scores)]
    best = boundaries[np.argmin(costs[boundaries])]
    if best == len(scores):
        return float(np.nextafter(scores[-1], np.inf))
    return float(scores[best])


# ---------------------------------------------------------------- cross-validation


def company_group_splits(df: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
    """Hold out companies in every sector with enough companies for validation.

    Folds are positional indexes into ``df``. A company is never on both sides
    of a fold. Single-company sectors stay in training in every fold so every
    validation sector has a training baseline.
    """
    n_companies = df[COMPANY_COL].nunique()
    if n_companies < 2:
        return []
    if SECTOR_COL in df.columns:
        counts = df.groupby(SECTOR_COL)[COMPANY_COL].nunique()
        usable = counts[counts >= 2]
        n_splits = min(CV_FOLDS, int(usable.min())) if len(usable) else 0
        sector_frames = [sub for sector, sub in df.groupby(SECTOR_COL) if sector in usable.index]
    else:
        n_splits = min(CV_FOLDS, n_companies)
        sector_frames = [df]
    if n_splits < 2:
        return []

    rng = np.random.default_rng(RANDOM_STATE)
    folds: list[list[str]] = [[] for _ in range(n_splits)]
    for sub in sector_frames:
        companies = np.array(sorted(sub[COMPANY_COL].unique()))
        rng.shuffle(companies)
        for i, company in enumerate(companies):
            folds[i % n_splits].append(str(company))

    codes = df[COMPANY_COL].astype(str).to_numpy()
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for held in folds:
        if not held:
            continue
        val_mask = np.isin(codes, held)
        if val_mask.all() or not val_mask.any():
            continue
        splits.append((np.flatnonzero(~val_mask), np.flatnonzero(val_mask)))
    return splits


def _metrics_by_sector(
    test_df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    kind: str,
    y_score: np.ndarray | None = None,
) -> dict[str, dict]:
    if SECTOR_COL not in test_df.columns:
        return {}
    sectors = test_df[SECTOR_COL].to_numpy()
    out: dict[str, dict] = {}
    for sector in sorted(set(sectors)):
        mask = sectors == sector
        if int(mask.sum()) < 2:
            continue
        if kind == "regression":
            out[str(sector)] = regression_metrics(y_true[mask], y_pred[mask])
        else:
            score = None if y_score is None else y_score[mask]
            out[str(sector)] = classification_metrics(y_true[mask], y_pred[mask], score)
    return out


def grouped_regression_cv(
    train_df: pd.DataFrame, estimator, feature_set: str
) -> dict[str, float]:
    """Summarize regression errors and R² on whole-company folds."""
    splits = company_group_splits(train_df)
    if not splits:
        return {f"{metric}_{stat}": None for metric in ("rmse", "r2") for stat in ("mean", "std")}
    scores = []
    for train_idx, val_idx in splits:
        fold_train, fold_val = add_sector_relative_targets(
            train_df.iloc[train_idx], train_df.iloc[val_idx]
        )
        X_tr, y_tr = build_xy(fold_train, REGRESSION_TARGET, feature_set)
        X_va, y_va = build_xy(fold_val, REGRESSION_TARGET, feature_set)
        model = clone(make_model_pipeline(fold_train, feature_set, estimator)).fit(X_tr, y_tr)
        scores.append(regression_metrics(y_va, model.predict(X_va)))
    return summarize_folds(scores)


def summarize_folds(rows) -> dict:
    summary = {}
    for metric in rows[0]:
        values = [row[metric] for row in rows if row[metric] is not None]
        summary[f"{metric}_mean"] = float(np.mean(values)) if values else None
        summary[f"{metric}_std"] = float(np.std(values)) if values else None
    return summary


def grouped_classification_cv(
    train_df: pd.DataFrame,
    estimator,
    feature_set: str,
    use_decision_function: bool = False,
    max_rows: int | None = None,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Grouped CV for the high-emitter task.

    The high-emitter cut is recomputed inside each sector from that fold's training
    companies, so validation companies never influence their own labels. Returns
    the F1 summary plus the out-of-fold labels and scores (used to tune the
    decision threshold).
    """
    summary: dict[str, Any] = {"f1_mean": None, "f1_std": None}
    splits = company_group_splits(train_df)
    if not splits:
        return summary, np.array([]), np.array([])

    pipe = make_model_pipeline(train_df, feature_set, estimator)
    f1_scores: list[float] = []
    oof_true: list[np.ndarray] = []
    oof_score: list[np.ndarray] = []
    for train_idx, val_idx in splits:
        fold_train, fold_val = add_sector_relative_targets(
            train_df.iloc[train_idx], train_df.iloc[val_idx]
        )

        if max_rows is not None and len(fold_train) > max_rows:
            fold_train = fold_train.sample(max_rows, random_state=RANDOM_STATE)
            summary["cv_training_rows_per_fold_cap"] = max_rows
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


def parameter_search(train_df, target, feature_set, estimator, grid, max_rows=None, scoring=None):
    """Compare candidates on identical held-out companies with training-only targets."""
    splits = company_group_splits(train_df)
    metric = "rmse" if target == REGRESSION_TARGET else "f1"
    default_scorer = "neg_root_mean_squared_error" if target == REGRESSION_TARGET else "f1"
    custom_scorer = get_scorer(scoring) if scoring and scoring != default_scorer else None
    if custom_scorer:
        metric = scoring
    candidates = list(ParameterGrid(grid))
    report = {"selection_metric": metric, "folds": len(splits), "fit_row_cap": max_rows,
              "best_params": {}, "candidates": []}
    if not splits:
        return report

    def score_fold(train_idx, val_idx):
        train, val = add_sector_relative_targets(train_df.iloc[train_idx], train_df.iloc[val_idx])
        if max_rows is not None and len(train) > max_rows:
            train = train.sample(max_rows, random_state=RANDOM_STATE)
        X_tr, y_tr = build_xy(train, target, feature_set)
        X_va, y_va = build_xy(val, target, feature_set)
        prep = make_model_pipeline(train, feature_set, estimator)["prep"]
        X_tr = prep.fit_transform(X_tr, y_tr)
        X_va = prep.transform(X_va)
        scores = []
        for params in candidates:
            model = clone(estimator).set_params(**params).fit(X_tr, y_tr)
            prediction = model.predict(X_va)
            if target == REGRESSION_TARGET:
                scores.append(regression_metrics(y_va, prediction))
            else:
                scores.append({"f1": float(f1_score(y_va, prediction, zero_division=0))})
            if custom_scorer:
                scores[-1][metric] = float(custom_scorer(model, X_va, y_va))
        return scores

    folds = Parallel(n_jobs=min(2, len(splits)), prefer="threads")(
        delayed(score_fold)(tr, va) for tr, va in splits
    )
    for params, scores in zip(candidates, zip(*folds)):
        report["candidates"].append({"params": params, **summarize_folds(scores)})
    means = [row[f"{metric}_mean"] for row in report["candidates"]]
    best = np.argmin(means) if metric == "rmse" else np.argmax(means)
    report["best_params"] = candidates[int(best)]
    return report


def tune_tree(train_df, target, feature_set, estimator, scoring):
    """Compatibility entry point returning only the winning parameters."""
    return parameter_search(train_df, target, feature_set, estimator, TREE_PARAM_GRID,
                            TREE_SEARCH_MAX_ROWS, scoring=scoring)["best_params"]


# ---------------------------------------------------------------- fitting


def fit_regression_model(
    train_df: pd.DataFrame, test_df: pd.DataFrame, estimator, feature_set: str
) -> tuple[Pipeline, dict[str, Any]]:
    X_train, y_train = build_xy(train_df, REGRESSION_TARGET, feature_set)
    X_test, y_test = build_xy(test_df, REGRESSION_TARGET, feature_set)
    pipe = make_model_pipeline(train_df, feature_set, estimator).fit(X_train, y_train)
    pred_test = pipe.predict(X_test)
    metrics: dict[str, Any] = {
        "train": regression_metrics(y_train, pipe.predict(X_train)),
        "test": regression_metrics(y_test, pred_test),
        "test_by_sector": _metrics_by_sector(test_df, y_test, pred_test, "regression"),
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

    Both frames must already carry High_Emitter_Flag (see add_sector_relative_targets).
    """
    fit_df = train_df
    if cv_max_rows is not None and len(train_df) > cv_max_rows:
        # The kernel fit does not scale to a full daily panel. Test scores still
        # use every held-out company-day; the train score uses this subsample.
        fit_df = train_df.sample(cv_max_rows, random_state=RANDOM_STATE)
    X_train, y_train = build_xy(fit_df, CLASSIFICATION_TARGET, feature_set)
    X_test, y_test = build_xy(test_df, CLASSIFICATION_TARGET, feature_set)
    pipe = make_model_pipeline(fit_df, feature_set, estimator).fit(X_train, y_train)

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
        "test_by_sector": _metrics_by_sector(
            test_df, y_test, pred_test, "classification", score_test
        ),
        "cv": cv_summary,
    }
    if len(fit_df) != len(train_df):
        metrics["fit_rows_subsampled"] = int(len(fit_df))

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
        positive = np.flatnonzero(model.classes_ == 1)
        return pipe.predict_proba(X)[:, positive[0]] if positive.size else np.zeros(len(X))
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
