import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.preprocess import clean_data  # noqa: E402


def make_raw_frame(n_companies: int = 12, n_days: int = 60, seed: int = 0) -> pd.DataFrame:
    """Small synthetic frame with the same schema and structure as the Kaggle file."""
    rng = np.random.default_rng(seed)
    n = n_companies * n_days
    nonrenewable = rng.uniform(20_000, 120_000, n)
    renewable = rng.uniform(5_000, 80_000, n)
    emissions = nonrenewable * rng.uniform(0.0003, 0.0005, n)
    return pd.DataFrame(
        {
            "Company_ID": np.repeat([f"C{i:03d}" for i in range(n_companies)], n_days),
            "Date": np.tile(
                pd.date_range("2024-10-15", periods=n_days).strftime("%Y-%m-%d"),
                n_companies,
            ),
            "Sector": np.repeat(
                rng.choice(["Manufacturing", "Agriculture", "Energy"], n_companies), n_days
            ),
            "Total_Energy_Consumption_kWh": nonrenewable + renewable,
            "Renewable_Energy_Consumption_kWh": renewable,
            "NonRenewable_Energy_Consumption_kWh": nonrenewable,
            "Production_Output_Units": rng.uniform(1_000, 15_000, n),
            "Supply_Chain_Transport_Mode": rng.choice(["Truck", "Rail", "Ship", "Air"], n),
            "Carbon_Emission_tCO2e": emissions,
            "Energy_Cost_USD": (nonrenewable + renewable) * rng.uniform(0.08, 0.15, n),
            "Carbon_Tax_USD": emissions * rng.uniform(20, 50, n),
            "Expected_Renewable_Share_Percent": 100 * renewable / (nonrenewable + renewable),
            "Social_Impact_Score": rng.uniform(0, 1, n),
        }
    )


@pytest.fixture(scope="session")
def raw_df() -> pd.DataFrame:
    return make_raw_frame()


@pytest.fixture(scope="session")
def df(raw_df) -> pd.DataFrame:
    return clean_data(raw_df)


@pytest.fixture(autouse=True)
def results_in_tmp(tmp_path, monkeypatch):
    """Keep test runs from overwriting the real results/ folder."""
    monkeypatch.setattr("src.plots.RESULTS_DIR", tmp_path)
    return tmp_path
