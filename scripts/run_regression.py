"""Run one regression model, feature set, or the whole regression comparison."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.cli import model_command
from src.train_regression import regression_models, run_all_feature_sets

if __name__ == "__main__":
    model_command("regression", regression_models({}).keys(), run_all_feature_sets)
