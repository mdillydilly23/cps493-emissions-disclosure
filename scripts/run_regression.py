"""Run one regression model, feature set, or the whole regression comparison."""
from src.cli import model_command
from src.train_regression import regression_model_names, run_all_feature_sets

if __name__ == "__main__":
    model_command("regression", regression_model_names(), run_all_feature_sets)
