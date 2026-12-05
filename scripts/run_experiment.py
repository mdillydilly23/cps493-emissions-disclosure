"""Run one supporting experiment on the project dataset."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.cluster_companies import run_kmeans
from src.config import RESULTS_DIR
from src.diagnostics import data_diagnostics
from src.driver_recovery import driver_recovery
from src.experiments import split_and_balance_study
from src.load_data import load_dataset
from src.plots import save_correlation_plot, write_json
from src.preprocess import add_sector_relative_targets, clean_data, company_train_test_split
from src.temporal import TEMPORAL_MODELS, run_temporal_check
from src.train_regression import sector_linear_contrast


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="experiment", required=True)
    for name in ("diagnostics", "correlations", "kmeans", "sector-weights", "driver-recovery",
                 "split-and-balance"):
        commands.add_parser(name)
    temporal = commands.add_parser("temporal")
    temporal.add_argument("--model", choices=[*TEMPORAL_MODELS, "last_year_persistence"])
    args = parser.parse_args()
    name = args.experiment
    raw = load_dataset()
    df = clean_data(raw)
    if name == "sector-weights":
        result = sector_linear_contrast(*add_sector_relative_targets(*company_train_test_split(df)))
    elif name == "driver-recovery":
        result = driver_recovery(*company_train_test_split(df))
    elif name == "split-and-balance":
        train, _ = company_train_test_split(df)
        result = split_and_balance_study(train)
    elif name == "diagnostics":
        result = data_diagnostics(df)
        result["missing_raw_cells"] = int(raw.isna().sum().sum())
    elif name == "kmeans":
        run_kmeans(df)
        print(RESULTS_DIR / "kmeans_summary.json")
        return
    elif name == "temporal":
        result = run_temporal_check(df, model=args.model)
        if args.model:
            name = f"temporal_{args.model}"
    else:
        result = save_correlation_plot(df)
    filename = f"{name.replace('-', '_')}.json"
    write_json(filename, result)
    print(RESULTS_DIR / filename)


if __name__ == "__main__":
    main()
