"""Run one classification model, feature set, or the whole classification comparison."""
from src.cli import model_command
from src.train_classification import classification_model_names, run_all_feature_sets

if __name__ == "__main__":
    model_command("classification", classification_model_names(), run_all_feature_sets)
