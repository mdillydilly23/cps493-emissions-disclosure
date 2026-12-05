"""Export model scores, tuning evidence, and split sensitivity without refitting."""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import RESULTS_DIR


def export_tables(payload, directory):
    models = []
    candidates = []
    for task in ("regression", "classification"):
        for feature_set, group in payload[task]["feature_sets"].items():
            for name, model in group.items():
                if isinstance(model, dict) and "metrics" in model:
                    for split in ("train", "test", "cv"):
                        models.append({"task": task, "feature_set": feature_set, "model": name,
                                       "split": split, **model["metrics"][split]})
            searches = ({"decision_tree_limited": group["tree_search"]} if task == "regression"
                        else group["parameter_searches"])
            for name, search in searches.items():
                for row in search["candidates"]:
                    candidates.append({
                        "task": task, "feature_set": feature_set, "model": name,
                        "selected": row["params"] == search["best_params"],
                        **row["params"], **{k: v for k, v in row.items() if k != "params"},
                    })
    pd.DataFrame(models).to_csv(directory / "model_scores.csv", index=False)
    pd.DataFrame(candidates).to_csv(directory / "tuning_candidates.csv", index=False)
    runs = pd.json_normalize(payload["split_and_balance"]["runs"])
    runs.to_csv(directory / "split_and_balance.csv", index=False)


if __name__ == "__main__":
    export_tables(json.loads((RESULTS_DIR / "model_comparison.json").read_text()), RESULTS_DIR)
    print(f"Wrote comparison tables to {RESULTS_DIR}")
