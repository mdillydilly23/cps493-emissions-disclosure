import pytest

from src.config import DATE_COL
from src.dataset import build_dataset
from src.preprocess import clean_data, company_train_test_split


@pytest.fixture(scope="session")
def raw_df():
    """All 144 companies over three complete years, so a year lag has a prior year."""
    return build_dataset(n_per_industry=8, years=(2021, 2022, 2023))


@pytest.fixture(scope="session")
def df(raw_df):
    return clean_data(raw_df)


@pytest.fixture(scope="session")
def split(df):
    # Every company and year, two days per month: keeps multi-model runs practical.
    return company_train_test_split(df[df[DATE_COL].str[-2:].isin(["01", "15"])])


@pytest.fixture(autouse=True)
def results_in_tmp(tmp_path, monkeypatch):
    """Keep test runs from overwriting the real results/ folder."""
    monkeypatch.setattr("src.plots.RESULTS_DIR", tmp_path)
    return tmp_path
