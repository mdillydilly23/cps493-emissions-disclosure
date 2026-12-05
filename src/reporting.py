"""Tables and run metadata exported next to model_comparison.json."""

from __future__ import annotations

import os
import platform
import sys
from pathlib import Path

import pandas as pd


def environment_metadata() -> dict:
    """Versions and hardware that produced the results. Numbers can differ across machines."""
    import matplotlib
    import numpy
    import sklearn
    from threadpoolctl import threadpool_info

    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "numpy": numpy.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "matplotlib": matplotlib.__version__,
        "thread_pools": [
            {k: info.get(k) for k in ("user_api", "internal_api", "version", "num_threads", "architecture")}
            for info in threadpool_info()
        ],
    }


def _flatten_ci(prefix: str, ci: dict | None) -> dict:
    out = {}
    for metric, (low, high) in (ci or {}).items():
        out[f"{prefix}{metric}_ci_low"] = low
        out[f"{prefix}{metric}_ci_high"] = high
    return out


def export_tables(payload: dict, directory: Path) -> None:
    """model_scores, tuning_candidates, per-sector scores, split sensitivity, repeated splits."""
    models, candidates, sectors = [], [], []
    for task in ("regression", "classification"):
        for feature_set, group in payload[task]["feature_sets"].items():
            for name, model in group.items():
                if not (isinstance(model, dict) and "metrics" in model):
                    continue
                metrics = model["metrics"]
                for split in ("train", "test", "cv"):
                    row = {"task": task, "feature_set": feature_set, "model": name, "split": split,
                           **{k: v for k, v in metrics[split].items() if not isinstance(v, (dict, list))}}
                    if split == "test":
                        row.update(_flatten_ci("", metrics.get("test_ci95")))
                    models.append(row)
                for sector, scores in metrics.get("test_by_sector", {}).items():
                    sectors.append({"task": task, "feature_set": feature_set, "model": name, "sector": sector,
                                    **{k: v for k, v in scores.items() if k != "ci95"},
                                    **_flatten_ci("", scores.get("ci95"))})
            for name, search in group.get("parameter_searches", {}).items():
                for row in search["candidates"]:
                    candidates.append({
                        "task": task, "feature_set": feature_set, "model": name,
                        "selected": row["params"] == search["best_params"],
                        "selection_rule": search.get("selection_rule"),
                        **{f"param_{k}": v for k, v in row["params"].items()},
                        **{k: v for k, v in row.items() if k != "params"},
                    })
    pd.DataFrame(models).to_csv(directory / "model_scores.csv", index=False)
    pd.DataFrame(candidates).to_csv(directory / "tuning_candidates.csv", index=False)
    pd.DataFrame(sectors).to_csv(directory / "sector_scores.csv", index=False)
    if "split_and_balance" in payload:
        pd.json_normalize(payload["split_and_balance"]["runs"]).to_csv(directory / "split_and_balance.csv", index=False)
    if "repeated_splits" in payload:
        pd.DataFrame(payload["repeated_splits"]["runs"]).to_csv(directory / "repeated_splits.csv", index=False)
