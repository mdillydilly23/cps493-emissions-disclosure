from pathlib import Path

import pandas as pd

from src.config import FULL_DATA


def resolve_data_path() -> Path:
    if FULL_DATA.exists():
        return FULL_DATA
    raise FileNotFoundError(
        f"No dataset at {FULL_DATA}. Run: python scripts/build_sector_dataset.py"
    )


def load_dataset() -> pd.DataFrame:
    path = resolve_data_path()
    df = pd.read_csv(path)  # compression is inferred from the .gz suffix
    if df.empty:
        raise ValueError(f"Dataset at {path} is empty.")
    return df
