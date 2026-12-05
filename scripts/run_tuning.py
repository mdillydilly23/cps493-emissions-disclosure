"""Run a parameter comparison using development companies only."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import (
    FEATURE_SETS, REGRESSION_TARGET,
    RESULTS_DIR, TREE_PARAM_GRID, TREE_SEARCH_MAX_ROWS,
)
from src.evaluation import parameter_search
from src.load_data import load_dataset
from src.plots import write_json
from src.preprocess import clean_data, company_train_test_split
from src.train_classification import classification_models
from src.train_regression import regression_models


def main():
    classifiers = {spec.name: spec for spec in classification_models({}) if spec.search_grid}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["decision_tree_limited", *classifiers])
    parser.add_argument("--feature-set", required=True, choices=FEATURE_SETS)
    args = parser.parse_args()
    train, _ = company_train_test_split(clean_data(load_dataset()))
    if args.model == "decision_tree_limited":
        estimator = regression_models({})[args.model]
        result = parameter_search(train, REGRESSION_TARGET, args.feature_set, estimator,
                                  TREE_PARAM_GRID, TREE_SEARCH_MAX_ROWS)
    else:
        result = classifiers[args.model].search(train, args.feature_set)
    filename = f"tuning_{args.model}_{args.feature_set}.json"
    write_json(filename, result)
    print(result["best_params"], RESULTS_DIR / filename)


if __name__ == "__main__":
    main()
