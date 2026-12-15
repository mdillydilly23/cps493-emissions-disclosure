#!/usr/bin/env python3
"""Run the full model comparison and write metrics and figures to results/.

Only the data audit reads every company. Every model, the correlation plot, the
temporal check, and clustering use development companies; the 30 test companies are
scored once by the supervised models.
"""

import argparse
import json
import shutil
import time

from src.cli import repeatable_threads
from src.cluster_companies import run_kmeans
from src.config import (
    BLAS_THREADS,
    COMPANY_COL,
    COST_FN_WEIGHT,
    COST_FP_WEIGHT,
    CV_FOLDS,
    PARALLEL_JOBS,
    RANDOM_STATE,
    RESULTS_DIR,
    ROOT,
    SECTOR_COL,
    TEST_COMPANY_FRACTION,
)
from src.diagnostics import data_diagnostics, target_variance_decomposition
from src.driver_recovery import driver_recovery
from src.experiments import repeated_split_study, split_and_balance_study
from src.load_data import load_dataset, resolve_data_path
from src.plots import save_correlation_plot, write_json
from src.preprocess import add_sector_relative_targets, clean_data, company_train_test_split
from src.reporting import environment_metadata, export_tables
from src.temporal import run_temporal_check
from src.train_classification import run_all_feature_sets as run_clf
from src.train_regression import run_all_feature_sets as run_reg

# Each stage fills these keys of results/model_comparison.json. ``--only`` reruns the
# named stages and keeps every other key from the last saved run.
STAGES = {
    "diagnostics": ("data_diagnostics", "target_variance", "company_holdout", "correlations_top"),
    "regression": ("regression",),
    "classification": ("classification",),
    "temporal": ("temporal_check",),
    "kmeans": ("kmeans",),
    "driver_recovery": ("driver_recovery",),
    "split_and_balance": ("split_and_balance",),
    "repeated_splits": ("repeated_splits",),
}


def _diagnostics_stage(missing_raw_cells, df, train_df, test_df, train_labeled) -> dict:
    diagnostics = data_diagnostics(df)
    diagnostics["missing_raw_cells"] = missing_raw_cells
    return {
        "data_diagnostics": diagnostics,
        "target_variance": target_variance_decomposition(train_labeled),
        "company_holdout": {
            "seed": RANDOM_STATE, "requested_test_fraction": TEST_COMPANY_FRACTION,
            "test_companies_by_sector": {
                sector: sorted(rows[COMPANY_COL].unique().tolist())
                for sector, rows in test_df.groupby(SECTOR_COL)
            },
        },
        "correlations_top": save_correlation_plot(train_labeled),
    }


def build_comparison(stages=tuple(STAGES), previous: dict | None = None) -> dict:
    """Load and split the data once, then run the requested stages on that same split.

    ``previous`` is the last saved payload; its results are kept for stages not rerun.
    Each stage's wall-clock time is stored in ``stage_seconds``.
    """
    started = time.time()
    data_path = resolve_data_path()
    print(f"Using data: {data_path}")
    raw = load_dataset()
    df = clean_data(raw)
    train_df, test_df = company_train_test_split(df)
    train_labeled, _ = add_sector_relative_targets(train_df, test_df)
    missing_raw_cells = int(raw.isna().sum().sum())
    del raw

    runners = {
        "diagnostics": lambda: _diagnostics_stage(missing_raw_cells, df, train_df, test_df, train_labeled),
        "regression": lambda: {"regression": run_reg(train_df, test_df)},
        "classification": lambda: {"classification": run_clf(train_df, test_df)},
        "temporal": lambda: {"temporal_check": run_temporal_check(train_df)},
        "kmeans": lambda: {"kmeans": run_kmeans(train_df)},
        "driver_recovery": lambda: {"driver_recovery": driver_recovery(train_df, test_df)},
        "split_and_balance": lambda: {"split_and_balance": split_and_balance_study(train_df)},
        "repeated_splits": lambda: {"repeated_splits": repeated_split_study(df)},
    }
    payload = dict(previous or {})
    stage_seconds = dict(payload.get("stage_seconds", {}))
    stage_seconds["load_and_split"] = round(time.time() - started, 1)
    payload.update({
        "data_path": str(data_path.relative_to(ROOT)),
        "environment": {**environment_metadata(), "blas_threads_limit": BLAS_THREADS,
                        "parallel_jobs": PARALLEL_JOBS},
        "notes": {
            "question": (
                "Given scale, energy, activity, logistics, management, workforce, and "
                "financial features, can we predict whether a company is carbon-intensive "
                "relative to its own sector?"
            ),
            "feature_sets": {
                "operational": "All 60 stored predictors plus 3 calendar features.",
                "disclosure": "Metered physical quantities removed (45 stored predictors plus 3 calendar features).",
            },
            "target": (
                "Log company-year intensity minus the log training median company-year intensity in "
                "the same sector. A high emitter is above the training 75th percentile inside its sector."
            ),
            "leakage": "Scope 1, scope 2, operational tonnes, and both intensities are excluded from every feature set.",
            "validation": (
                f"Grouped CV (up to {CV_FOLDS} folds) holding out companies inside sectors "
                "with at least two training companies. "
                f"{TEST_COMPANY_FRACTION:.0%} of companies held out for test, also inside each sector. "
                "Intervals resample whole test companies."
            ),
            "cost": (
                f"Illustrative cost = {COST_FN_WEIGHT}*FN + {COST_FP_WEIGHT}*FP on the test confusion matrix, "
                "at the default threshold and at the median of per-fold cost-minimizing thresholds."
            ),
        },
    })
    for stage in STAGES:  # fixed order, whatever order the stages were requested in
        if stage not in stages:
            continue
        t0 = time.time()
        payload.update(runners[stage]())
        stage_seconds[stage] = round(time.time() - t0, 1)
        print(f"{stage} done in {stage_seconds[stage]:.0f} s.", flush=True)
    payload["stage_seconds"] = stage_seconds
    payload["_started"] = started

    return payload


def _print_summary(payload: dict) -> None:
    for feature_set, models in payload["regression"]["feature_sets"].items():
        print(f"\nRegression — {feature_set} (test RMSE / R²)")
        for name, entry in models.items():
            if isinstance(entry, dict) and "metrics" in entry:
                t = entry["metrics"]["test"]
                print(f"  {name:<28} {t['rmse']:7.3f}  {t['r2']:6.3f}")
    for feature_set, models in payload["classification"]["feature_sets"].items():
        print(f"\nClassification — {feature_set} (test F1 / ROC-AUC)")
        for name, entry in models.items():
            if isinstance(entry, dict) and "metrics" in entry:
                t = entry["metrics"]["test"]
                auc = f"{t['roc_auc']:.3f}" if t["roc_auc"] is not None else "  n/a"
                print(f"  {name:<36} {t['f1']:.3f}  {auc}")


def _write_report_files(payload: dict) -> None:
    """Single-model files and figure names used by the local LaTeX report (opt-in)."""
    reg, clf = payload["regression"], payload["classification"]
    counts = {k: reg[k] for k in ("n_train_rows", "n_test_rows")}
    lin = reg["feature_sets"]["operational"]["linear_regression"]
    write_json("regression_metrics.json", {
        "task": "regression", "target": lin["target"], "model": "LinearRegression",
        "metrics": lin["metrics"], **counts,
        "n_train_companies": reg["n_train_companies"], "n_test_companies": reg["n_test_companies"],
    })
    logit = clf["feature_sets"]["operational"]["logistic_regression"]
    write_json("classification_metrics.json", {
        "task": "classification", "target": logit["target"], "model": "LogisticRegression",
        "metrics": logit["metrics"], **counts,
    })
    copies = [
        ("regression_scatter_linear_operational.png", "regression_test_scatter.png"),
        ("classification_cm_logistic_regression_operational.png", "classification_confusion_matrix.png"),
        ("classification_roc_operational.png", "classification_roc.png"),
    ]
    for src, dst in copies:
        if (RESULTS_DIR / src).exists():
            shutil.copy(RESULTS_DIR / src, RESULTS_DIR / dst)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-files", action="store_true",
                        help="Also write the single-model files used by the local LaTeX report.")
    parser.add_argument("--only", nargs="+", choices=list(STAGES), metavar="STAGE",
                        help="Rerun only these stages and keep the rest of the last saved "
                             f"results/model_comparison.json. Stages: {', '.join(STAGES)}.")
    args = parser.parse_args()
    saved = RESULTS_DIR / "model_comparison.json"
    previous = None
    if args.only:
        if not saved.exists():
            parser.error(f"--only needs a previous full run; {saved.relative_to(ROOT)} does not exist.")
        previous = json.loads(saved.read_text())
    stages = tuple(args.only) if args.only else tuple(STAGES)
    with repeatable_threads():
        payload = build_comparison(stages, previous)
    elapsed = round(time.time() - payload.pop("_started"), 1)
    if args.only:
        payload["partial_rerun"] = {"stages": list(stages), "seconds": elapsed}
    else:
        payload.pop("partial_rerun", None)
        payload["runtime_seconds"] = elapsed
    write_json("model_comparison.json", payload)
    export_tables(payload, RESULTS_DIR)
    if args.report_files:
        _write_report_files(payload)
    _print_summary(payload)
    print("\nStage times (s): " + ", ".join(f"{k} {v:.0f}" for k, v in payload["stage_seconds"].items()))
    print(f"Wrote results/model_comparison.json and figures in {elapsed:.0f} s.")


if __name__ == "__main__":
    main()
