#!/usr/bin/env python3
"""Run the full model comparison and write metrics and figures to results/."""

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cluster_companies import run_kmeans  # noqa: E402
from src.config import (  # noqa: E402
    COMPANY_COL,
    SECTOR_COL,
    RANDOM_STATE,
    COST_FN_WEIGHT,
    COST_FP_WEIGHT,
    CV_FOLDS,
    RESULTS_DIR,
    TEST_COMPANY_FRACTION,
)
from scripts.summarize_results import export_tables
from src.driver_recovery import driver_recovery
from src.experiments import split_and_balance_study
from src.diagnostics import data_diagnostics  # noqa: E402
from src.load_data import load_dataset, resolve_data_path  # noqa: E402
from src.plots import save_correlation_plot, write_json  # noqa: E402
from src.preprocess import clean_data, company_train_test_split  # noqa: E402
from src.temporal import run_temporal_check  # noqa: E402
from src.train_classification import run_all_feature_sets as run_clf  # noqa: E402
from src.train_regression import run_all_feature_sets as run_reg  # noqa: E402


def build_comparison() -> dict:
    """Load and split the data once, then run every experiment on that same split."""
    data_path = resolve_data_path()
    print(f"Using data: {data_path}")
    raw = load_dataset()
    df = clean_data(raw)
    train_df, test_df = company_train_test_split(df)

    diagnostics = data_diagnostics(df)
    diagnostics["missing_raw_cells"] = int(raw.isna().sum().sum())
    del raw
    correlations = save_correlation_plot(df)

    reg = run_reg(train_df, test_df)
    print("Regression done.")
    clf = run_clf(train_df, test_df)
    print("Classification done.")
    temporal = run_temporal_check(df)
    kmeans = run_kmeans(df)
    print("Temporal check and k-means done.")

    return {
        "data_path": str(data_path.relative_to(ROOT)),
        "data_diagnostics": diagnostics,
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
        "notes": {
            "question": (
                "Given scale, energy, activity, logistics, management, workforce, and "
                "financial features, can we predict whether a company is carbon-intensive "
                "relative to its own sector?"
            ),
            "feature_sets": {
                "operational": "All 60 grouped predictors, including energy and activity quantities.",
                "disclosure": "Physical quantities removed, including daily water and waste.",
            },
            "target": (
                "Log emissions intensity minus the log training median intensity in the same "
                "sector. A high emitter is above the training 75th percentile inside its sector."
            ),
            "leakage": (
                "Scope 1, scope 2, operational tonnes, and emissions intensity are excluded "
                "from every feature set."
            ),
            "validation": (
                f"Grouped CV (up to {CV_FOLDS} folds) holding out companies inside sectors "
                "with at least two training companies. "
                f"{TEST_COMPANY_FRACTION:.0%} of companies held out for test, also inside each sector."
            ),
            "cost": (
                f"Illustrative cost = {COST_FN_WEIGHT}*FN + {COST_FP_WEIGHT}*FP on the test "
                "confusion matrix, at the default threshold and at a threshold tuned on "
                "out-of-fold training scores."
            ),
        },
    }


def _print_summary(payload: dict) -> None:
    for feature_set, models in payload["regression"]["feature_sets"].items():
        print(f"\nRegression — {feature_set} (test RMSE / R²)")
        for name, entry in models.items():
            if isinstance(entry, dict) and "metrics" in entry:
                t = entry["metrics"]["test"]
                print(f"  {name:<28} {t['rmse']:7.2f}  {t['r2']:6.3f}")
    for feature_set, models in payload["classification"]["feature_sets"].items():
        print(f"\nClassification — {feature_set} (test F1 / ROC-AUC)")
        for name, entry in models.items():
            if isinstance(entry, dict) and "metrics" in entry:
                t = entry["metrics"]["test"]
                auc = f"{t['roc_auc']:.3f}" if t["roc_auc"] is not None else "  n/a"
                print(f"  {name:<36} {t['f1']:.3f}  {auc}")


def _write_legacy_outputs(payload: dict) -> None:
    """Single-model files and figure names used by the local LaTeX report."""
    reg, clf = payload["regression"], payload["classification"]
    counts = {k: reg[k] for k in ("n_train_rows", "n_test_rows")}
    lin = reg["feature_sets"]["operational"]["linear_regression"]
    write_json(
        "regression_metrics.json",
        {
            "task": "regression",
            "target": lin["target"],
            "model": "LinearRegression",
            "metrics": lin["metrics"],
            **counts,
            "n_train_companies": reg["n_train_companies"],
            "n_test_companies": reg["n_test_companies"],
        },
    )
    logit = clf["feature_sets"]["operational"]["logistic_regression"]
    write_json(
        "classification_metrics.json",
        {
            "task": "classification",
            "target": logit["target"],
            "model": "LogisticRegression",
            "metrics": logit["metrics"],
            **counts,
        },
    )
    copies = [
        ("regression_scatter_linear_operational.png", "regression_test_scatter.png"),
        (
            "classification_cm_logistic_regression_operational.png",
            "classification_confusion_matrix.png",
        ),
        ("classification_roc_operational.png", "classification_roc.png"),
    ]
    for src, dst in copies:
        if (RESULTS_DIR / src).exists():
            shutil.copy(RESULTS_DIR / src, RESULTS_DIR / dst)


def main() -> None:
    payload = build_comparison()
    write_json("model_comparison.json", payload)
    export_tables(payload, RESULTS_DIR)
    _write_legacy_outputs(payload)
    _print_summary(payload)
    print("\nWrote results/model_comparison.json and figures.")


if __name__ == "__main__":
    main()
