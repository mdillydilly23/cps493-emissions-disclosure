"""Run one classification model, feature set, or the whole classification comparison."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.cli import model_command
from src.train_classification import classification_models, run_all_feature_sets

if __name__ == "__main__":
    model_command("classification", [s.name for s in classification_models({})], run_all_feature_sets)
