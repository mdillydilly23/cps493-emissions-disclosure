"""Run one parameter search using development companies only."""
import argparse

from src.cli import repeatable_threads
from src.config import CLASSIFICATION_TARGET, FEATURE_SETS, REGRESSION_TARGET, RESULTS_DIR
from src.evaluation import parameter_search
from src.load_data import load_dataset
from src.plots import write_json
from src.preprocess import clean_data, company_train_test_split
from src.train_classification import classification_models
from src.train_regression import regression_models


def main():
    regressors = {spec.name: spec for spec in regression_models() if spec.grid}
    classifiers = {spec.name: spec for spec in classification_models() if spec.search_grid}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=[*regressors, *classifiers])
    parser.add_argument("--feature-set", required=True, choices=FEATURE_SETS)
    args = parser.parse_args()
    with repeatable_threads():
        train, _ = company_train_test_split(clean_data(load_dataset()))
        if args.model in regressors:
            spec = regressors[args.model]
            result = parameter_search(train, REGRESSION_TARGET, args.feature_set, spec.estimator,
                                      spec.grid, spec.fit_row_cap, simpler=spec.simpler).report
        else:
            result = classifiers[args.model].search(train, args.feature_set).report
            result["target"] = CLASSIFICATION_TARGET
    filename = f"tuning_{args.model}_{args.feature_set}.json"
    write_json(filename, result)
    print(result["best_params"], RESULTS_DIR / filename)


if __name__ == "__main__":
    main()
