"""Feature transforms shared by the models: calendar, unit-aware scaling, probes."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import COMPANY_COL, DATE_COL, EXTENSIVE_UNITS, REVENUE_COL
from src.dataset import feature_units

PROBE_PREFIX = "Probe_Noise_"


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Weekend flag and the position in the year. Known in advance for any date."""
    out = df.copy()
    dates = pd.to_datetime(out[DATE_COL], format="mixed")
    angle = 2.0 * np.pi * (dates.dt.day_of_year.to_numpy() - 1) / 365.25
    out["Is_Weekend"] = (dates.dt.day_of_week.to_numpy() >= 5).astype(int)
    out["Season_Sin"] = np.sin(angle)
    out["Season_Cos"] = np.cos(angle)
    return out


def extensive_columns(columns) -> list[str]:
    """Columns whose dictionary unit is an amount that grows with company size."""
    units = feature_units()
    return [column for column in columns if units.get(column) in EXTENSIVE_UNITS]


def unit_aware(frame: pd.DataFrame) -> pd.DataFrame:
    """log1p of each extensive quantity, plus log1p(quantity / revenue).

    Intensity is emissions per unit of revenue, so quantities per unit of revenue
    and logs match the target's form. Units come from the feature dictionary; no
    knowledge of which columns drive emissions is used. Other columns pass through.
    """
    out = frame.copy()
    revenue = frame[REVENUE_COL] if REVENUE_COL in frame else None
    for column in extensive_columns(frame.columns):
        out[column] = np.log1p(frame[column])
        if revenue is not None and column != REVENUE_COL:
            out[f"{column}_per_revenue"] = np.log1p(frame[column] / revenue)
    return out


def probe_names(n: int) -> list[str]:
    return [f"{PROBE_PREFIX}{i + 1}" for i in range(n)]


def add_probe_features(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Random columns that are constant within each company, like the noise features.

    They have no relation to emissions, so any importance they receive shows how much
    a model can gain from memorizing companies.
    """
    out = df.copy()
    rng = np.random.default_rng(seed)
    companies = np.array(sorted(out[COMPANY_COL].astype(str).unique()))
    for name in probe_names(n):
        values = pd.Series(rng.normal(size=len(companies)), index=companies)
        out[name] = out[COMPANY_COL].astype(str).map(values).to_numpy()
    return out
