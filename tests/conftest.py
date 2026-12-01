import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dataset import build_dataset  # noqa: E402
from src.preprocess import clean_data  # noqa: E402


@pytest.fixture(scope="session")
def raw_df():
    """Daily rows for the model tests.

    All 144 companies, and three complete years, so a linear model can beat a
    mean baseline and a year-lag has a prior year to read. The committed file
    is every day of 2020–2024.
    """
    return build_dataset(n_per_industry=8, years=(2021, 2022, 2023))


@pytest.fixture(scope="session")
def df(raw_df):
    return clean_data(raw_df)


@pytest.fixture(autouse=True)
def results_in_tmp(tmp_path, monkeypatch):
    """Keep test runs from overwriting the real results/ folder."""
    monkeypatch.setattr("src.plots.RESULTS_DIR", tmp_path)
    return tmp_path
