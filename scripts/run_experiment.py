"""Run one supporting experiment on the project dataset.

Everything except `diagnostics` (a whole-file integrity audit) uses development
companies only, so the locked test companies are not examined.
"""
import argparse

from src.cli import repeatable_threads
from src.cluster_companies import run_kmeans
from src.config import RESULTS_DIR
from src.diagnostics import data_diagnostics, target_variance_decomposition
from src.driver_recovery import driver_recovery
from src.experiments import negative_control_study, repeated_split_study, split_and_balance_study
from src.load_data import load_dataset
from src.plots import save_correlation_plot, write_json
from src.preprocess import add_sector_relative_targets, clean_data, company_train_test_split
from src.temporal import TEMPORAL_MODELS, run_temporal_check
from src.train_regression import sector_linear_contrast


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="experiment", required=True)
    for name in ("diagnostics", "correlations", "kmeans", "sector-weights", "driver-recovery",
                 "split-and-balance", "repeated-splits", "variance", "negative-control"):
        commands.add_parser(name)
    temporal = commands.add_parser("temporal")
    temporal.add_argument("--model", choices=[*TEMPORAL_MODELS, "last_year_persistence"])
    args = parser.parse_args()
    name = args.experiment
    with repeatable_threads():
        raw = load_dataset()
        df = clean_data(raw)
        train, test = company_train_test_split(df)
        if name == "sector-weights":
            result = sector_linear_contrast(*add_sector_relative_targets(train, test))
        elif name == "driver-recovery":
            result = driver_recovery(train, test)
        elif name == "split-and-balance":
            result = split_and_balance_study(train)
        elif name == "repeated-splits":
            result = repeated_split_study(df)
        elif name == "negative-control":
            result = negative_control_study(train)
        elif name == "variance":
            result = target_variance_decomposition(add_sector_relative_targets(train, test)[0])
        elif name == "diagnostics":
            result = data_diagnostics(df)
            result["missing_raw_cells"] = int(raw.isna().sum().sum())
        elif name == "kmeans":
            run_kmeans(train)
            print(RESULTS_DIR / "kmeans_summary.json")
            return
        elif name == "temporal":
            result = run_temporal_check(train, model=args.model)
            if args.model:
                name = f"temporal_{args.model}"
        else:
            result = save_correlation_plot(add_sector_relative_targets(train, test)[0])
    filename = f"{name.replace('-', '_')}.json"
    write_json(filename, result)
    print(RESULTS_DIR / filename)


if __name__ == "__main__":
    main()
