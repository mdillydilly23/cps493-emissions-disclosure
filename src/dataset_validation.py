"""Checks that a company-day file is usable for the within-sector comparison."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import (
    COMPANY_COL,
    DATE_COL,
    HIGH_EMITTER_TRAIN_QUANTILE,
    INDUSTRY_COL,
    INTENSITY_COL,
    MANUFACTURING_SECTOR,
    MAX_FEATURE_CORRELATION,
    MIN_OPERATIONAL_FEATURES,
    OPERATIONAL_COL,
    RETAIL_SECTOR,
    REVENUE_COL,
    SCOPE1_COL,
    SCOPE2_COL,
    SECTOR_COL,
    YEAR_COL,
    operational_feature_names,
)
from src.dataset import ZERO_OUTSIDE, _days_in_year

# One rounding to four significant digits moves a value by at most 5e-4 relative.
IDENTITY_RTOL = 6e-4


def numeric_model_features(df: pd.DataFrame) -> list[str]:
    return [
        column
        for column in operational_feature_names()
        if column in df.columns and pd.api.types.is_numeric_dtype(df[column])
    ]


def top_correlations(df: pd.DataFrame, k: int = 8) -> list[tuple[str, str, float]]:
    columns = numeric_model_features(df)
    corr = np.array(df[columns].corr().abs().to_numpy(), dtype=float, copy=True)
    np.fill_diagonal(corr, 0.0)
    pairs: list[tuple[str, str, float]] = []
    # Each unordered pair once: walk the upper triangle.
    for i in range(len(columns)):
        for j in range(i + 1, len(columns)):
            value = corr[i, j]
            if np.isnan(value):
                continue
            pairs.append((columns[i], columns[j], float(value)))
    pairs.sort(key=lambda item: item[2], reverse=True)
    return pairs[:k]


def validate_dataset(df: pd.DataFrame) -> dict[str, float | str]:
    """Raise if the file is missing features, copies a column, or ignores sector."""
    features = operational_feature_names()
    if len(features) < MIN_OPERATIONAL_FEATURES:
        raise ValueError(f"Need at least {MIN_OPERATIONAL_FEATURES} features, found {len(features)}.")
    missing = [column for column in features if column not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing features: {missing}.")

    numeric = numeric_model_features(df)
    constant = [column for column in numeric if df[column].nunique(dropna=False) < 2]
    if constant:
        raise ValueError(f"Constant numeric features: {constant}.")
    pairs = top_correlations(df, k=8)
    if pairs and pairs[0][2] > MAX_FEATURE_CORRELATION:
        rendered = ", ".join(f"{a} & {b} ({value:.3f})" for a, b, value in pairs)
        raise ValueError(
            f"Numeric features are not distinguishable. Highest |correlations|: {rendered}."
        )

    sector_n = df.groupby(COMPANY_COL)[SECTOR_COL].nunique()
    industry_n = df.groupby(COMPANY_COL)[INDUSTRY_COL].nunique()
    if sector_n.max() != 1 or industry_n.max() != 1:
        raise ValueError("Sector and industry must be constant inside each company.")
    n_days = _assert_complete_calendar(df)

    retail = df[SECTOR_COL] == RETAIL_SECTOR
    manufacturing = df[SECTOR_COL] == MANUFACTURING_SECTOR
    for col, sectors in ZERO_OUTSIDE.items():
        if df.loc[~df[SECTOR_COL].isin(sectors), col].ne(0).any():
            raise ValueError(f"{col} has nonzero observations outside its applicable sectors.")
    # Operational tonnes and intensity are rebuilt from the stored numbers and rounded
    # once, so each identity holds to one 4-significant-digit rounding.
    if not np.allclose(df[SCOPE1_COL] + df[SCOPE2_COL], df[OPERATIONAL_COL], rtol=IDENTITY_RTOL, atol=0):
        raise ValueError("The scope components must sum to operational emissions.")
    expected_intensity = df[OPERATIONAL_COL] * _days_in_year(df[DATE_COL]) / df[REVENUE_COL]
    if not np.allclose(expected_intensity, df[INTENSITY_COL], rtol=IDENTITY_RTOL, atol=0):
        raise ValueError("Intensity must agree with annualized daily emissions per unit of revenue.")
    crops = df[INDUSTRY_COL] == "Crops"
    if not (df.loc[crops, "Livestock_Animal_Units"] == 0).all():
        raise ValueError("Crop specialists must not carry livestock.")

    intensity = df[INTENSITY_COL]
    manufacturing_intensity = float(intensity[manufacturing].median())
    retail_intensity = float(intensity[retail].median())
    ratio = manufacturing_intensity / retail_intensity
    if ratio < 10:
        raise ValueError(
            f"Heavy manufacturing intensity must be at least 10x retail; ratio is {ratio:.2f}."
        )

    retail_cut = float(intensity[retail].quantile(HIGH_EMITTER_TRAIN_QUANTILE))
    manufacturing_tonnes = float(df.loc[manufacturing, OPERATIONAL_COL].median())
    comparable = df.loc[
        retail
        & (intensity > retail_cut)
        & (df[OPERATIONAL_COL] < manufacturing_tonnes)
    ]
    if comparable.empty:
        raise ValueError(
            "Expected a high-intensity retailer whose absolute tonnes sit below a typical mill."
        )

    if (df[REVENUE_COL] <= 0).any() or (df[OPERATIONAL_COL] <= 0).any():
        raise ValueError("Revenue and operational emissions must be positive.")
    if df[features + [SCOPE1_COL, SCOPE2_COL, OPERATIONAL_COL, INTENSITY_COL]].isna().any().any():
        raise ValueError("Features and emission columns must not contain missing values.")

    return {
        "n_rows": float(len(df)),
        "n_companies": float(df[COMPANY_COL].nunique()),
        "n_days": float(n_days),
        "n_features": float(len(features)),
        "max_abs_correlation": pairs[0][2],
        "max_abs_correlation_pair": f"{pairs[0][0]} & {pairs[0][1]}",
        "manufacturing_to_retail_intensity_ratio": ratio,
    }


def _assert_complete_calendar(df: pd.DataFrame) -> int:
    """Check that every company has each calendar day once and return the day count."""
    if DATE_COL not in df.columns:
        raise ValueError("Dataset must include Date, with one row per company per day.")
    dates = pd.to_datetime(df[DATE_COL], errors="coerce", format="mixed").dt.normalize()
    if dates.isna().any():
        raise ValueError("Date must be a calendar date.")
    if not np.array_equal(dates.dt.year.to_numpy(), df[YEAR_COL].to_numpy()):
        raise ValueError("Reporting_Year must match the calendar year of Date.")
    expected = {
        int(year): len(pd.date_range(f"{int(year)}-01-01", f"{int(year)}-12-31"))
        for year in pd.unique(df[YEAR_COL])
    }
    counted = (
        dates.groupby([df[COMPANY_COL], df[YEAR_COL]], sort=False)
        .agg(["size", "nunique"])
        .reset_index()
    )
    for row in counted.itertuples(index=False):
        company, year, size, nunique = row
        wanted = expected[int(year)]
        if int(size) != wanted or int(nunique) != wanted:
            raise ValueError(
                f"{company} {int(year)} has {int(nunique)} distinct dates "
                f"({int(size)} rows); expected {wanted} calendar days."
            )
    years_per_company = df.groupby(COMPANY_COL)[YEAR_COL].nunique()
    if int(years_per_company.min()) != len(expected):
        raise ValueError("Every company must appear in every reporting year.")
    return int(dates.nunique())
