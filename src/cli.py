"""Shared terminal interface for fitting either task independently."""
import argparse

from src.config import FEATURE_SETS, RESULTS_DIR
from src.load_data import load_dataset
from src.plots import write_json
from src.preprocess import clean_data, company_train_test_split


def model_command(task, names, runner):
    parser = argparse.ArgumentParser(description=f"Fit and evaluate {task} models on held-out companies.")
    parser.add_argument("--model", choices=names, help="Default: all models for this task.")
    parser.add_argument("--feature-set", choices=FEATURE_SETS, help="Default: both feature sets.")
    args = parser.parse_args()
    split = company_train_test_split(clean_data(load_dataset()))
    result = runner(*split, feature_sets=(args.feature_set,) if args.feature_set else FEATURE_SETS,
                    model=args.model)
    filename = f"{task}_{args.model or 'all'}_{args.feature_set or 'both'}.json"
    write_json(filename, result)
    print(RESULTS_DIR / filename)
