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
    REGRESSION_TARGET,
    RETAIL_SECTOR,
    SECTOR_COL,
    YEAR_COL,
)
from src.dataset import ZERO_OUTSIDE, feature_signal
from src.dataset_validation import top_correlations
from src.preprocess import feature_columns


def data_diagnostics(df: pd.DataFrame) -> dict:
    """Audit of the whole file (integrity checks, not modeling; uses no targets)."""
    features = feature_columns(df, FEATURE_SET_OPERATIONAL)
    stored = [c for c in features if c in sum(FEATURE_GROUPS.values(), [])]
    pairs = top_correlations(df, k=1)
    intensity = df.groupby(SECTOR_COL)[INTENSITY_COL].median()
    tonnes = df.groupby(SECTOR_COL)[OPERATIONAL_COL].median()
    manufacturing = float(intensity[MANUFACTURING_SECTOR])
    retail = float(intensity[RETAIL_SECTOR])
    days = pd.to_datetime(df[DATE_COL], format="mixed").dt.normalize()
    signal_counts = pd.Series([feature_signal(c) for c in stored]).value_counts().to_dict()
    return {
        "companies_by_sector": df.groupby(SECTOR_COL)[COMPANY_COL].nunique().to_dict(),
        "duplicate_company_days": int(pd.DataFrame({"company": df[COMPANY_COL], "day": days}).duplicated().sum()),
        "structural_zero_violations": {
            col: int(df.loc[~df[SECTOR_COL].isin(sectors), col].ne(0).sum())
            for col, sectors in ZERO_OUTSIDE.items()
        },
        "industry_determines_sector": bool(df.groupby(INDUSTRY_COL)[SECTOR_COL].nunique().eq(1).all()),
        "grid_factor_determined_by_region_and_year": bool(
            df.groupby(["Region", YEAR_COL])["Grid_Emission_Factor_t_per_MWh"].nunique().eq(1).all()
        ),
        "n_rows": int(len(df)),
        "n_companies": int(df[COMPANY_COL].nunique()),
        "n_company_years": int(df.groupby([COMPANY_COL, YEAR_COL]).ngroups),
        "n_calendar_days": int(days.nunique()),
        "n_features_stored": len(stored),
        "n_features_operational": len(features),
        "n_features_disclosure": len(feature_columns(df, FEATURE_SET_DISCLOSURE)),
        "features_by_group": {group: len(columns) for group, columns in FEATURE_GROUPS.items()},
        "features_by_signal": signal_counts,
        "max_abs_feature_correlation": pairs[0][2],
        "max_abs_feature_correlation_pair": [pairs[0][0], pairs[0][1]],
        "sector_nunique_per_company_max": int(df.groupby(COMPANY_COL)[SECTOR_COL].nunique().max()),
        "industry_nunique_per_company_max": int(df.groupby(COMPANY_COL)[INDUSTRY_COL].nunique().max()),
        "intensity_median_by_sector": {str(sector): float(value) for sector, value in intensity.items()},
        "operational_median_tonnes_by_sector": {str(sector): float(value) for sector, value in tonnes.items()},
        "manufacturing_to_retail_intensity_ratio": manufacturing / retail,
    }


def target_variance_decomposition(labeled: pd.DataFrame) -> dict:
    """Share of target variance between industries, companies, years, and days (training rows)."""
    y = labeled[REGRESSION_TARGET]
    industry = labeled.groupby(INDUSTRY_COL)[REGRESSION_TARGET].transform("mean")
    company = labeled.groupby(COMPANY_COL)[REGRESSION_TARGET].transform("mean")
    company_year = labeled.groupby([COMPANY_COL, YEAR_COL])[REGRESSION_TARGET].transform("mean")
    total = float(y.var(ddof=0))
    parts = {
        "between_industries": float(industry.var(ddof=0)),
        "between_companies_within_industry": float((company - industry).var(ddof=0)),
        "between_years_within_company": float((company_year - company).var(ddof=0)),
        "within_company_year": float((y - company_year).var(ddof=0)),
    }
    return {"total_variance": total, **{f"{k}_share": v / total for k, v in parts.items()}}
