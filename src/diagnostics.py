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
from src.dataset import top_correlations
from src.preprocess import feature_columns


def data_diagnostics(df: pd.DataFrame) -> dict:
    features = feature_columns(df, FEATURE_SET_OPERATIONAL)
    pairs = top_correlations(df, k=1)
    intensity = df.groupby(SECTOR_COL)[INTENSITY_COL].median()
    tonnes = df.groupby(SECTOR_COL)[OPERATIONAL_COL].median()
    manufacturing = float(intensity[MANUFACTURING_SECTOR])
    retail = float(intensity[RETAIL_SECTOR])
    return {
        "n_rows": int(len(df)),
        "n_companies": int(df[COMPANY_COL].nunique()),
        "n_calendar_days": (
            int(pd.to_datetime(df[DATE_COL], format="mixed").dt.normalize().nunique())
            if DATE_COL in df.columns
            else 0
        ),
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
