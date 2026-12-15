"""Shared terminal helpers: thread pinning and the single-task model commands."""
import argparse
import warnings
from contextlib import contextmanager

from threadpoolctl import threadpool_limits

from src.config import BLAS_THREADS, FEATURE_SETS, RESULTS_DIR
from src.load_data import load_dataset
from src.plots import write_json
from src.preprocess import clean_data, company_train_test_split


@contextmanager
def repeatable_threads():
    """Limit BLAS threads: linear-model results otherwise change with the thread count.

    Also silences one benign warning: a validation company can carry a category (an
    industry or region) absent from a fold's training rows; it is encoded as all zeros.
    """
    with threadpool_limits(limits=BLAS_THREADS, user_api="blas"), warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Found unknown categories")
        yield


def model_command(task, names, runner):
    parser = argparse.ArgumentParser(description=f"Fit and evaluate {task} models on held-out companies.")
    parser.add_argument("--model", choices=list(names), help="Default: all models for this task.")
    parser.add_argument("--feature-set", choices=FEATURE_SETS, help="Default: both feature sets.")
    args = parser.parse_args()
    with repeatable_threads():
        split = company_train_test_split(clean_data(load_dataset()))
        result = runner(*split, feature_sets=(args.feature_set,) if args.feature_set else FEATURE_SETS,
                        model=args.model)
    filename = f"{task}_{args.model or 'all'}_{args.feature_set or 'both'}.json"
    write_json(filename, result)
    print(RESULTS_DIR / filename)
