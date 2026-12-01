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
    """Full teaching file. A smaller draw does not support 60 features."""
    return build_dataset()


@pytest.fixture(scope="session")
def df(raw_df):
    return clean_data(raw_df)


@pytest.fixture(autouse=True)
def results_in_tmp(tmp_path, monkeypatch):
    """Keep test runs from overwriting the real results/ folder."""
    monkeypatch.setattr("src.plots.RESULTS_DIR", tmp_path)
    return tmp_path
