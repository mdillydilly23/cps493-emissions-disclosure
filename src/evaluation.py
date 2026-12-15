"""Metrics, grouped cross-validation, tuning, uncertainty, and model fitting shared by both tasks."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from scipy.integrate import trapezoid
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    get_scorer,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import Pipeline

from src.config import (
    BOOTSTRAP_DRAWS,
    CLASSIFICATION_TARGET,
    COMPANY_COL,
    COST_FN_WEIGHT,
    COST_FP_WEIGHT,
    CV_FOLDS,
    PARALLEL_JOBS,
    PERMUTATION_REPEATS,
    RANDOM_STATE,
    REGRESSION_TARGET,
    SECTOR_COL,
)
from src.preprocess import add_sector_relative_targets, build_xy, make_model_pipeline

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
        "average_precision": None,
    }
    if y_score is not None and len(np.unique(y_true)) > 1:
        out["roc_auc"] = float(roc_auc_score(y_true, y_score))
        out["average_precision"] = float(average_precision_score(y_true, y_score))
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


def fold_median_threshold(fold_labels: list[np.ndarray], fold_scores: list[np.ndarray]) -> float:
    """Median of the per-fold cost-minimizing cutoffs.

    The pooled out-of-fold cost curve can have distant minima of nearly equal cost,
    so a tiny numerical change can move a pooled argmin far away. The median of the
    fold optima is stable.
    """
    return float(np.median([cost_minimizing_threshold(y, s) for y, s in zip(fold_labels, fold_scores)]))


# ---------------------------------------------------------------- uncertainty


def _company_draws(companies: np.ndarray, n_boot: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Bootstrap counts of each company (n_boot x n_companies) and each row's company code."""
    ids, codes = np.unique(np.asarray(companies).astype(str), return_inverse=True)
    rng = np.random.default_rng(seed)
    picks = rng.integers(len(ids), size=(n_boot, len(ids)))
    counts = np.zeros((n_boot, len(ids)))
    np.add.at(counts, (np.repeat(np.arange(n_boot), len(ids)), picks.ravel()), 1)
    return counts, codes


def regression_ci(
    y: np.ndarray, pred: np.ndarray, companies: np.ndarray, n_boot: int = BOOTSTRAP_DRAWS,
    seed: int = RANDOM_STATE,
) -> dict[str, list[float]]:
    """95% intervals for RMSE and R² when whole companies are resampled."""
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    counts, codes = _company_draws(companies, n_boot, seed)
    stats = np.column_stack([np.ones_like(y), y, y * y, (y - pred) ** 2])
    per_company = np.zeros((counts.shape[1], 4))
    np.add.at(per_company, codes, stats)
    n, sum_y, sum_y2, sse = (counts @ per_company).T
    rmse = np.sqrt(sse / n)
    r2 = 1.0 - sse / (sum_y2 - sum_y**2 / n)
    return {"rmse": np.percentile(rmse, [2.5, 97.5]).tolist(), "r2": np.percentile(r2, [2.5, 97.5]).tolist()}


def classification_ci(
    y: np.ndarray, pred: np.ndarray, score: np.ndarray | None, companies: np.ndarray,
    n_boot: int = BOOTSTRAP_DRAWS, seed: int = RANDOM_STATE,
) -> dict[str, list[float]]:
    """95% intervals for F1 (default threshold), ROC-AUC, and average precision."""
    y, pred = np.asarray(y, int), np.asarray(pred, int)
    counts, codes = _company_draws(companies, n_boot, seed)
    stats = np.column_stack([(y == 1) & (pred == 1), (y == 0) & (pred == 1), (y == 1) & (pred == 0)]).astype(float)
    per_company = np.zeros((counts.shape[1], 3))
    np.add.at(per_company, codes, stats)
    tp, fp, fn = (counts @ per_company).T
    with np.errstate(invalid="ignore", divide="ignore"):
        f1 = np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), 0.0)
    out = {"f1": np.percentile(f1, [2.5, 97.5]).tolist()}
    if score is not None and len(np.unique(y)) > 1:
        # Sort once. Each draw then only reweights rows: a company drawn twice counts
        # twice, a company not drawn counts zero. This gives the same curves as
        # building every resampled dataset row by row, without copying or re-sorting.
        order = np.argsort(np.asarray(score, float), kind="stable")[::-1]
        sorted_score, sorted_y, sorted_codes = np.asarray(score, float)[order], y[order], codes[order]
        block_ends = np.r_[np.flatnonzero(np.diff(sorted_score)), len(sorted_score) - 1]
        auc, ap = [], []
        for draw in counts:
            pair = _weighted_auc_ap(sorted_y, draw[sorted_codes], block_ends)
            if pair is not None:
                auc.append(pair[0])
                ap.append(pair[1])
        out["roc_auc"] = np.percentile(auc, [2.5, 97.5]).tolist()
        out["average_precision"] = np.percentile(ap, [2.5, 97.5]).tolist()
    return out


def _weighted_auc_ap(sorted_y: np.ndarray, weight: np.ndarray, block_ends: np.ndarray) -> tuple[float, float] | None:
    """ROC-AUC and average precision of one bootstrap draw, given row weights.

    Rows are sorted by descending score and ``block_ends`` marks the last row of each
    run of tied scores. The arithmetic follows ``sklearn.metrics.roc_curve``/``auc``
    and ``average_precision_score`` step for step, so with whole-number weights the
    result matches scoring the expanded (row-repeated) sample exactly.
    """
    total = np.cumsum(weight)[block_ends]
    positives = np.cumsum(weight * sorted_y)[block_ends]
    present = np.diff(total, prepend=0.0) > 0  # tied-score runs with no drawn company do not exist
    tps = positives[present]
    fps = total[present] - tps
    if tps[-1] == 0 or fps[-1] == 0:
        return None  # one class only: sklearn would refuse, and the old loop skipped it
    roc_fps, roc_tps = fps, tps
    if len(fps) > 2:  # roc_curve(drop_intermediate=True)
        keep = np.flatnonzero(np.r_[True, np.logical_or(np.diff(fps, 2), np.diff(tps, 2)), True])
        roc_fps, roc_tps = fps[keep], tps[keep]
    roc_fps, roc_tps = np.r_[0.0, roc_fps], np.r_[0.0, roc_tps]
    auc = float(trapezoid(roc_tps / roc_tps[-1], roc_fps / roc_fps[-1]))
    precision = np.r_[(tps / (tps + fps))[::-1], 1.0]
    recall = np.r_[(tps / tps[-1])[::-1], 0.0]
    ap = float(max(0.0, -np.sum(np.diff(recall) * precision[:-1])))
    return auc, ap


# ---------------------------------------------------------------- cross-validation


def _recording_warnings(function: Callable, item: tuple):
    """Run in a worker process and return its warnings, which would otherwise bypass
    the parent's filters (for example, tests that turn ConvergenceWarning into an error)."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = function(*item)
    return result, [(w.category, str(w.message)) for w in caught]


def run_parallel(function: Callable, items: list[tuple], processes: bool = False) -> list:
    """Call ``function(*item)`` for every item on up to PARALLEL_JOBS workers, results in order.

    Threads share the training data without copying it and suit work done inside
    compiled code that releases Python's global lock. ``processes=True`` uses separate
    worker processes instead, for fits whose solvers hold that lock; joblib hands them
    large arrays through shared memory-mapped files. Every worker is held to one BLAS
    and one OpenMP thread, the same limit as the main process, and each call is
    independent and deterministic, so results never depend on the number of workers.
    """
    if not items:
        return []
    n_jobs = min(PARALLEL_JOBS, len(items))
    if n_jobs == 1:
        return [function(*item) for item in items]
    if processes:
        with parallel_config(backend="loky", inner_max_num_threads=1):
            outcomes = Parallel(n_jobs=n_jobs)(delayed(_recording_warnings)(function, item) for item in items)
        for _, caught in outcomes:  # replay worker warnings under this process's filters
            for category, message in caught:
                warnings.warn(message, category, stacklevel=2)
        return [result for result, _ in outcomes]
    return Parallel(n_jobs=n_jobs, prefer="threads")(delayed(function)(*item) for item in items)


def company_group_splits(df: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
    """Hold out companies in every sector with enough companies for validation.

    Folds are positional indexes into ``df``. A company is never on both sides
    of a fold. Single-company sectors stay in training in every fold so every
    validation sector has a training baseline. Each sector starts filling at a
    different fold so the leftover companies do not all land in the last fold.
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
    for offset, sub in enumerate(sector_frames):
        companies = np.array(sorted(sub[COMPANY_COL].unique()))
        rng.shuffle(companies)
        for i, company in enumerate(companies):
            folds[(i + offset) % n_splits].append(str(company))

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


def summarize_folds(rows) -> dict:
    """Mean and sample standard deviation (ddof=1) of each fold metric."""
    summary = {}
    for metric in rows[0]:
        values = [row[metric] for row in rows if row[metric] is not None]
        summary[f"{metric}_mean"] = float(np.mean(values)) if values else None
        summary[f"{metric}_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else None
    return summary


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
    companies = test_df[COMPANY_COL].to_numpy()
    out: dict[str, dict] = {}
    for sector in sorted(set(sectors)):
        mask = sectors == sector
        if int(mask.sum()) < 2:
            continue
        if kind == "regression":
            entry = regression_metrics(y_true[mask], y_pred[mask])
            entry["ci95"] = regression_ci(y_true[mask], y_pred[mask], companies[mask])
        else:
            score = None if y_score is None else y_score[mask]
            entry = classification_metrics(y_true[mask], y_pred[mask], score)
        entry["n_companies"] = int(len(np.unique(companies[mask])))
        out[str(sector)] = entry
    return out


def grouped_regression_cv(train_df: pd.DataFrame, estimator, feature_set: str) -> dict[str, float]:
    """Summarize regression errors and R² on whole-company folds."""
    splits = company_group_splits(train_df)
    if not splits:
        return {f"{metric}_{stat}": None for metric in ("rmse", "r2") for stat in ("mean", "std")}

    def score_fold(train_idx, val_idx):
        fold_train, fold_val = add_sector_relative_targets(train_df.iloc[train_idx], train_df.iloc[val_idx])
        X_tr, y_tr = build_xy(fold_train, REGRESSION_TARGET, feature_set)
        X_va, y_va = build_xy(fold_val, REGRESSION_TARGET, feature_set)
        model = clone(make_model_pipeline(fold_train, feature_set, estimator)).fit(X_tr, y_tr)
        return regression_metrics(y_va, model.predict(X_va))

    return summarize_folds(run_parallel(score_fold, splits))


@dataclass
class ClassificationCV:
    """Grouped CV summary plus per-fold out-of-fold labels and scores."""

    summary: dict[str, Any]
    fold_labels: list[np.ndarray] = field(default_factory=list)
    fold_scores: list[np.ndarray] = field(default_factory=list)


def _fold_classification_scores(y_va, prediction, score) -> dict[str, float | None]:
    out = {"f1": float(f1_score(y_va, prediction, zero_division=0)), "average_precision": None, "roc_auc": None}
    if score is not None and len(np.unique(y_va)) > 1:
        out["average_precision"] = float(average_precision_score(y_va, score))
        out["roc_auc"] = float(roc_auc_score(y_va, score))
    return out


def grouped_classification_cv(
    train_df: pd.DataFrame,
    estimator,
    feature_set: str,
    use_decision_function: bool = False,
    max_rows: int | None = None,
) -> ClassificationCV:
    """Grouped CV for the high-emitter task with fold-local sector cutoffs."""
    splits = company_group_splits(train_df)
    if not splits:
        return ClassificationCV({"f1_mean": None, "f1_std": None})
    pipe = make_model_pipeline(train_df, feature_set, estimator)

    def score_fold(train_idx, val_idx):
        fold_train, fold_val = add_sector_relative_targets(train_df.iloc[train_idx], train_df.iloc[val_idx])
        capped = max_rows is not None and len(fold_train) > max_rows
        if capped:
            fold_train = fold_train.sample(max_rows, random_state=RANDOM_STATE)
        X_tr, y_tr = build_xy(fold_train, CLASSIFICATION_TARGET, feature_set)
        X_va, y_va = build_xy(fold_val, CLASSIFICATION_TARGET, feature_set)
        model = clone(pipe).fit(X_tr, y_tr)
        score = positive_scores(model, X_va, use_decision_function)
        return _fold_classification_scores(y_va, model.predict(X_va), score), y_va, score, capped

    rows, labels, scores = [], [], []
    summary: dict[str, Any] = {}
    for row, y_va, score, capped in run_parallel(score_fold, splits):
        rows.append(row)
        if capped:
            summary["cv_training_rows_per_fold_cap"] = max_rows
        if score is not None:
            labels.append(y_va)
            scores.append(score)
    summary.update(summarize_folds(rows))
    return ClassificationCV(summary, labels, scores)


# ---------------------------------------------------------------- tuning


@dataclass
class SearchResult:
    report: dict[str, Any]
    best_summary: dict[str, Any]
    cv: ClassificationCV | None = None


def _edge_parameters(grid: dict, best: dict) -> list[str]:
    edges = []
    for name, values in grid.items():
        numeric = [v for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]
        if len(numeric) >= 2 and best.get(name) in (min(numeric), max(numeric)):
            edges.append(name)
    return edges


def parameter_search(
    train_df,
    target,
    feature_set,
    estimator,
    grid,
    max_rows=None,
    scoring=None,
    simpler: Callable[[dict], Any] | None = None,
    use_decision_function: bool = False,
) -> SearchResult:
    """Compare candidates on identical held-out companies with fold-local targets.

    Regression minimizes RMSE. Classification maximizes average precision, a
    threshold-free score, because the operating threshold is tuned separately.
    With ``simpler`` (params -> sort key, smaller = simpler), the simplest candidate
    within one standard error of the best is chosen. Otherwise exact ties keep the
    first candidate in grid order.
    """
    splits = company_group_splits(train_df)
    regression = target == REGRESSION_TARGET
    metric = "rmse" if regression else "average_precision"
    custom_scorer = get_scorer(scoring) if scoring else None
    if custom_scorer:
        metric = scoring
    candidates = list(ParameterGrid(grid))
    report: dict[str, Any] = {"selection_metric": metric, "folds": len(splits), "fit_row_cap": max_rows,
                              "selection_rule": "one standard error" if simpler else "best mean",
                              "best_params": {}, "candidates": []}
    if not splits:
        return SearchResult(report, {})

    def prepare_fold(train_idx, val_idx):
        train, val = add_sector_relative_targets(train_df.iloc[train_idx], train_df.iloc[val_idx])
        if max_rows is not None and len(train) > max_rows:
            train = train.sample(max_rows, random_state=RANDOM_STATE)
        X_tr, y_tr = build_xy(train, target, feature_set)
        X_va, y_va = build_xy(val, target, feature_set)
        pipe = make_model_pipeline(train, feature_set, estimator)
        if "prep" in pipe.named_steps:
            prep = pipe.named_steps["prep"]
            X_tr = prep.fit_transform(X_tr, y_tr)
            X_va = prep.transform(X_va)
        return X_tr, y_tr, X_va, y_va

    def score_candidate(fold, params):
        X_tr, y_tr, X_va, y_va = fold
        model = clone(estimator).set_params(**params).fit(X_tr, y_tr)
        prediction = model.predict(X_va)
        score = None
        if regression:
            row = regression_metrics(y_va, prediction)
        else:
            score = _bare_scores(model, X_va, use_decision_function)
            row = _fold_classification_scores(y_va, prediction, score)
        if custom_scorer:
            row[metric] = float(custom_scorer(model, X_va, y_va))
        return row, score

    # Every (fold, candidate) fit is independent and deterministic, so they can run at
    # the same time in any order. Results come back in submission order, which keeps
    # the report identical to running them one after another.
    prepared = run_parallel(prepare_fold, splits)
    tasks = [(fold, params) for fold in prepared for params in candidates]
    outcomes = run_parallel(score_candidate, tasks, processes=True)
    folds = []
    for f, (_, _, _, y_va) in enumerate(prepared):
        chunk = outcomes[f * len(candidates):(f + 1) * len(candidates)]
        folds.append(([row for row, _ in chunk], y_va, [score for _, score in chunk]))
    per_candidate = list(zip(*[rows for rows, _, _ in folds]))
    for params, rows in zip(candidates, per_candidate):
        report["candidates"].append({"params": params, **summarize_folds(list(rows))})

    means = np.array([row[f"{metric}_mean"] for row in report["candidates"]], dtype=float)
    lower_is_better = metric == "rmse"
    best = int(np.argmin(means) if lower_is_better else np.argmax(means))
    if simpler is not None:
        sd = report["candidates"][best][f"{metric}_std"] or 0.0
        se = sd / np.sqrt(len(splits))
        eligible = [i for i, m in enumerate(means) if (m <= means[best] + se if lower_is_better else m >= means[best] - se)]
        best = min(eligible, key=lambda i: simpler(candidates[i]))
    report["best_params"] = candidates[best]
    report["edge_parameters"] = _edge_parameters(grid, candidates[best])
    if report["edge_parameters"]:
        warnings.warn(
            f"{type(estimator).__name__} selected a grid edge for {report['edge_parameters']} "
            f"({candidates[best]}); the optimum may lie outside the grid.",
            stacklevel=2,
        )
    best_summary = {k: v for k, v in report["candidates"][best].items() if k != "params"}
    cv = None
    if not regression:
        labels = [y_va for _, y_va, _ in folds]
        scores = [fold_scores[best] for _, _, fold_scores in folds]
        if all(s is not None for s in scores):
            cv = ClassificationCV(best_summary, labels, scores)
    return SearchResult(report, best_summary, cv)


# ---------------------------------------------------------------- fitting


def fit_regression_model(
    train_df: pd.DataFrame, test_df: pd.DataFrame, estimator, feature_set: str,
    cv_summary: dict | None = None,
) -> tuple[Pipeline, dict[str, Any], np.ndarray]:
    X_train, y_train = build_xy(train_df, REGRESSION_TARGET, feature_set)
    X_test, y_test = build_xy(test_df, REGRESSION_TARGET, feature_set)
    pipe = make_model_pipeline(train_df, feature_set, estimator).fit(X_train, y_train)
    pred_test = pipe.predict(X_test)
    metrics: dict[str, Any] = {
        "train": regression_metrics(y_train, pipe.predict(X_train)),
        "test": regression_metrics(y_test, pred_test),
        "test_ci95": regression_ci(y_test, pred_test, test_df[COMPANY_COL].to_numpy()),
        "test_by_sector": _metrics_by_sector(test_df, y_test, pred_test, "regression"),
        "cv": cv_summary if cv_summary is not None else grouped_regression_cv(train_df, estimator, feature_set),
    }
    return pipe, metrics, pred_test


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
    cv: ClassificationCV | None = None,
) -> ClassificationFit:
    """Fit on labeled training companies and evaluate on labeled held-out companies.

    Both frames must already carry High_Emitter_Flag (see add_sector_relative_targets).
    ``cv`` reuses the fold scores of a parameter search instead of refitting the folds.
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
    if cv is None:
        cv = grouped_classification_cv(train_df, estimator, feature_set, use_decision_function, cv_max_rows)
    companies = test_df[COMPANY_COL].to_numpy()
    metrics: dict[str, Any] = {
        "train": classification_metrics(y_train, pipe.predict(X_train), positive_scores(pipe, X_train, use_decision_function)),
        "test": classification_metrics(y_test, pred_test, score_test),
        "test_ci95": classification_ci(y_test, pred_test, score_test, companies),
        "test_by_sector": _metrics_by_sector(test_df, y_test, pred_test, "classification", score_test),
        "cv": cv.summary,
    }
    if len(fit_df) != len(train_df):
        metrics["fit_rows_subsampled"] = int(len(fit_df))

    cost_tuned = None
    if tune_threshold and score_test is not None and cv.fold_scores:
        cutoff = fold_median_threshold(cv.fold_labels, cv.fold_scores)
        tuned_pred = (score_test >= cutoff).astype(int)
        cost_tuned = {"threshold": cutoff, "threshold_rule": "median of per-fold optima",
                      **illustrative_cost(y_test, tuned_pred)}

    return ClassificationFit(
        pipe=pipe,
        metrics=metrics,
        y_test=y_test,
        pred_test=pred_test,
        score_test=score_test,
        cost_default=illustrative_cost(y_test, pred_test),
        cost_tuned=cost_tuned,
    )


def _bare_scores(model, X, use_decision_function: bool) -> np.ndarray | None:
    if use_decision_function and hasattr(model, "decision_function"):
        return model.decision_function(X)
    if hasattr(model, "predict_proba"):
        positive = np.flatnonzero(model.classes_ == 1)
        return model.predict_proba(X)[:, positive[0]] if positive.size else np.zeros(len(X))
    return None


def positive_scores(pipe: Pipeline, X: pd.DataFrame, use_decision_function: bool) -> np.ndarray | None:
    model = pipe.named_steps["model"]
    if use_decision_function and hasattr(model, "decision_function"):
        return pipe.decision_function(X)
    if hasattr(model, "predict_proba"):
        positive = np.flatnonzero(model.classes_ == 1)
        return pipe.predict_proba(X)[:, positive[0]] if positive.size else np.zeros(len(X))
    return None


# ---------------------------------------------------------------- importance


def permutation_importance_groups(
    pipe: Pipeline,
    X: pd.DataFrame,
    y: np.ndarray,
    scoring: str,
    groups: dict[str, list[str]],
    within: pd.Series | None = None,
    n_repeats: int = PERMUTATION_REPEATS,
    seed: int = RANDOM_STATE,
) -> list[dict[str, float]]:
    """Drop in held-out score when a group of columns is shuffled together.

    A group can be one column or a feature family. With ``within`` (e.g. Sector),
    rows are shuffled inside each sector so a retailer never receives a mill's
    throughput. Returns mean and standard deviation across repeats, largest first.
    """
    scorer = get_scorer(scoring)
    rng = np.random.default_rng(seed)
    baseline = scorer(pipe, X, y)
    blocks = [np.arange(len(X))] if within is None else [np.flatnonzero(within.to_numpy() == g) for g in np.unique(within)]
    rows = []
    for name, columns in groups.items():
        columns = [c for c in columns if c in X.columns]
        if not columns:
            continue
        drops = []
        for _ in range(n_repeats):
            shuffled = X.copy()
            values = shuffled[columns].to_numpy(copy=True)
            for block in blocks:
                values[block] = values[rng.permutation(block)]
            shuffled[columns] = values
            drops.append(baseline - scorer(pipe, shuffled, y))
        rows.append({"feature": name, "importance": float(np.mean(drops)), "std": float(np.std(drops, ddof=1))})
    return sorted(rows, key=lambda row: row["importance"], reverse=True)
