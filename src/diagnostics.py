"""Checks that the company-day file is usable for a within-sector comparison."""

from __future__ import annotations

import pandas as pd

from src.config import (
    COMPANY_COL,
    DATE_COL,
    FEATURE_GROUPS,
    FEATURE_SET_DISCLOSURE,
    FEATURE_SET_OPERATIONAL,
    INDUSTRY_COL,
    INTENSITY_COL,
    MANUFACTURING_SECTOR,
    OPERATIONAL_COL,
    RETAIL_SECTOR,
    SECTOR_COL,
)
from src.dataset import ZERO_OUTSIDE, top_correlations
from src.preprocess import feature_columns


def data_diagnostics(df: pd.DataFrame) -> dict:
    features = feature_columns(df, FEATURE_SET_OPERATIONAL)
    pairs = top_correlations(df, k=1)
    intensity = df.groupby(SECTOR_COL)[INTENSITY_COL].median()
    tonnes = df.groupby(SECTOR_COL)[OPERATIONAL_COL].median()
    manufacturing = float(intensity[MANUFACTURING_SECTOR])
    retail = float(intensity[RETAIL_SECTOR])
    days = pd.to_datetime(df[DATE_COL], format="mixed").dt.normalize()
    return {
        "companies_by_sector": df.groupby(SECTOR_COL)[COMPANY_COL].nunique().to_dict(),
        "duplicate_company_days": int(pd.DataFrame({"company": df[COMPANY_COL], "day": days}).duplicated().sum()),
        "structural_zero_violations": {
            col: int(df.loc[~df[SECTOR_COL].isin(sectors), col].ne(0).sum())
            for col, sectors in ZERO_OUTSIDE.items()
        },
        "industry_determines_sector": bool(df.groupby(INDUSTRY_COL)[SECTOR_COL].nunique().eq(1).all()),
        "grid_factor_determined_by_region_and_year": bool(
            df.groupby(["Region", "Reporting_Year"])["Grid_Emission_Factor_t_per_MWh"].nunique().eq(1).all()
        ),
        "n_rows": int(len(df)),
        "n_companies": int(df[COMPANY_COL].nunique()),
        "n_calendar_days": int(days.nunique()),
        "n_features_operational": len(features),
        "n_features_disclosure": len(feature_columns(df, FEATURE_SET_DISCLOSURE)),
        "features_by_group": {group: len(columns) for group, columns in FEATURE_GROUPS.items()},
        "max_abs_feature_correlation": pairs[0][2],
        "max_abs_feature_correlation_pair": [pairs[0][0], pairs[0][1]],
        "sector_nunique_per_company_max": int(df.groupby(COMPANY_COL)[SECTOR_COL].nunique().max()),
        "industry_nunique_per_company_max": int(
            df.groupby(COMPANY_COL)[INDUSTRY_COL].nunique().max()
        ),
        "intensity_median_by_sector": {str(sector): float(value) for sector, value in intensity.items()},
        "operational_median_tonnes_by_sector": {
            str(sector): float(value) for sector, value in tonnes.items()
        },
        "manufacturing_to_retail_intensity_ratio": manufacturing / retail,
    }
