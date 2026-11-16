"""Checks on how the dataset was generated. These shape how results should be read."""

from __future__ import annotations

import pandas as pd

from src.config import COMPANY_COL, DATE_COL, REGRESSION_TARGET

TAX_COL = "Carbon_Tax_USD"
NONRENEWABLE_COL = "NonRenewable_Energy_Consumption_kWh"


def _ratio_summary(numerator: pd.Series, denominator: pd.Series) -> dict[str, float]:
    ratio = (numerator / denominator.where(denominator != 0)).dropna()
    return {
        "min": float(ratio.min()),
        "max": float(ratio.max()),
        "mean": float(ratio.mean()),
        "std": float(ratio.std()),
    }


def data_diagnostics(df: pd.DataFrame) -> dict:
    y = df[REGRESSION_TARGET]
    company_means = df.groupby(COMPANY_COL)[REGRESSION_TARGET].mean()
    out: dict = {
        "n_rows": int(len(df)),
        "n_companies": int(df[COMPANY_COL].nunique()),
        "missing_values": int(df.isna().sum().sum()),
        "emissions_std_all_rows": float(y.std()),
        # Small relative to the row-level spread => companies are near-interchangeable.
        "emissions_std_between_company_means": float(company_means.std()),
    }

    # A tightly bounded ratio means the column is the target times a random rate.
    if TAX_COL in df.columns:
        out["carbon_tax_per_tonne"] = _ratio_summary(df[TAX_COL], y)
    if NONRENEWABLE_COL in df.columns:
        out["emissions_per_nonrenewable_kwh"] = _ratio_summary(y, df[NONRENEWABLE_COL])

    # Day-to-day persistence within a company; near zero means no time-series signal.
    if DATE_COL in df.columns:
        ordered = df.sort_values([COMPANY_COL, DATE_COL])
        lagged = ordered.groupby(COMPANY_COL)[REGRESSION_TARGET].shift(1)
        if lagged.notna().sum() > 2:
            out["emissions_lag1_autocorrelation"] = float(
                ordered[REGRESSION_TARGET].corr(lagged)
            )

    # Text attributes that change within a company are per-row, not company traits.
    text_cols = [
        c
        for c in df.columns
        if c not in (COMPANY_COL, DATE_COL) and not pd.api.types.is_numeric_dtype(df[c])
    ]
    out["mean_distinct_values_per_company"] = {
        c: float(df.groupby(COMPANY_COL)[c].nunique().mean()) for c in text_cols
    }
    return out
