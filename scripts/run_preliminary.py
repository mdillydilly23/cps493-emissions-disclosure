#!/usr/bin/env python3
"""Run the full model comparison and write metrics and figures to results/.

Only the data audit reads every company. Every model, the correlation plot, the
temporal check, and clustering use development companies; the 30 test companies are
scored once by the supervised models.
"""

import argparse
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


def build_comparison() -> dict:
    """Load and split the data once, then run every experiment on that same split."""
    started = time.time()
    data_path = resolve_data_path()
    print(f"Using data: {data_path}")
    raw = load_dataset()
    df = clean_data(raw)
    train_df, test_df = company_train_test_split(df)
    train_labeled, _ = add_sector_relative_targets(train_df, test_df)

    diagnostics = data_diagnostics(df)
    diagnostics["missing_raw_cells"] = int(raw.isna().sum().sum())
    del raw
    correlations = save_correlation_plot(train_labeled)

    reg = run_reg(train_df, test_df)
    print("Regression done.")
    clf = run_clf(train_df, test_df)
    print("Classification done.")
    temporal = run_temporal_check(train_df)
    kmeans = run_kmeans(train_df)
    print("Temporal check and k-means done.")
    repeated = repeated_split_study(df)
    print("Repeated splits done.")

    return {
        "data_path": str(data_path.relative_to(ROOT)),
        "environment": {**environment_metadata(), "blas_threads_limit": BLAS_THREADS},
        "data_diagnostics": diagnostics,
        "target_variance": target_variance_decomposition(train_labeled),
        "company_holdout": {
            "seed": RANDOM_STATE, "requested_test_fraction": TEST_COMPANY_FRACTION,
            "test_companies_by_sector": {
                sector: sorted(rows[COMPANY_COL].unique().tolist())
                for sector, rows in test_df.groupby(SECTOR_COL)
            },
        },
        "correlations_top": correlations,
        "regression": reg,
        "classification": clf,
        "temporal_check": temporal,
        "kmeans": kmeans,
        "driver_recovery": driver_recovery(train_df, test_df),
        "split_and_balance": split_and_balance_study(train_df),
        "repeated_splits": repeated,
        "runtime_seconds": None,
        "_started": started,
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
    }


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
    args = parser.parse_args()
    with repeatable_threads():
        payload = build_comparison()
    payload["runtime_seconds"] = round(time.time() - payload.pop("_started"), 1)
    write_json("model_comparison.json", payload)
    export_tables(payload, RESULTS_DIR)
    if args.report_files:
        _write_report_files(payload)
    _print_summary(payload)
    print(f"\nWrote results/model_comparison.json and figures in {payload['runtime_seconds']:.0f} s.")


if __name__ == "__main__":
    main()
