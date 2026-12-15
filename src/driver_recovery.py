"""Positive control: can held-out companies' synthetic sector drivers be recovered?

The target is a company-year quantity, so the control works on company-year means:
quantities per unit of revenue use that year's total activity.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline

from src.config import (
    AGRICULTURE_SECTOR,
    COMPANY_COL,
    ENERGY_SECTOR,
    INDUSTRY_COL,
    IT_SECTOR,
    MANUFACTURING_SECTOR,
    REGRESSION_TARGET,
    RETAIL_SECTOR,
    REVENUE_COL,
    SECTOR_COL,
    TRANSPORT_SECTOR,
    YEAR_COL,
)
from src.evaluation import company_group_splits, regression_metrics, summarize_folds
from src.plots import save_driver_weights
from src.preprocess import add_sector_relative_targets, make_preprocessor

# Transformations mirror the simulator's published functional form. Every slope
# and industry intercept is estimated from this experiment's training companies.
# Each tuple lists log activity/revenue terms, followed by untransformed rates.
DRIVERS = {
    MANUFACTURING_SECTOR: (["Process_Throughput_Tonnes", "Fuel_Consumption_GJ"],
                           ["Thermal_Efficiency_Percent", "Recycled_Input_Share"]),
    RETAIL_SECTOR: (["Purchased_Electricity_MWh", "Floor_Area_m2"],
                    ["Renewable_Electricity_Share", "Cold_Chain_Share"]),
    ENERGY_SECTOR: (["Generation_MWh"], ["Fossil_Generation_Share", "Renewable_Electricity_Share"]),
    TRANSPORT_SECTOR: (["Vehicle_Km"], ["Average_Load_Factor", "Air_Freight_Share"]),
    AGRICULTURE_SECTOR: (["Agricultural_Land_Ha"], []),
    IT_SECTOR: (["Data_Center_IT_Load_MWh"], ["Power_Usage_Effectiveness", "Renewable_Electricity_Share"]),
}


def company_years(frame: pd.DataFrame) -> pd.DataFrame:
    numeric = frame.select_dtypes(include=[np.number]).columns.drop(YEAR_COL, errors="ignore")
    keys = [COMPANY_COL, YEAR_COL]
    means = frame.groupby(keys)[list(numeric)].mean()
    labels = frame.groupby(keys)[[SECTOR_COL, INDUSTRY_COL]].first()
    return means.join(labels).reset_index()


def _features(frame, sector):
    quantities, rates = DRIVERS[sector]
    features = frame[[INDUSTRY_COL, *rates]].copy()
    for col in quantities:
        features[f"log({col}/revenue)"] = np.log((frame[col] / frame[REVENUE_COL]).clip(lower=1e-9))
    if sector in (RETAIL_SECTOR, IT_SECTOR):
        features["log(grid factor)"] = np.log(frame["Grid_Emission_Factor_t_per_MWh"])
    if sector == AGRICULTURE_SECTOR:
        features["log(fertilizer per ha)"] = np.log(frame["Fertilizer_kg_per_Ha"])
        features["log1p(livestock/revenue)"] = np.log1p(frame["Livestock_Animal_Units"] / frame[REVENUE_COL])
    return features


def _evaluate(train, test):
    train, test = add_sector_relative_targets(train, test)
    train, test = company_years(train), company_years(test)
    predictions = {name: pd.Series(index=test.index, dtype=float)
                   for name in ("industry_mean", "sector_driver_linear")}
    weights = {}
    for sector, held in test.groupby(SECTOR_COL):
        tr = train[train[SECTOR_COL] == sector]
        y = tr[REGRESSION_TARGET]
        means = y.groupby(tr[INDUSTRY_COL]).mean()
        predictions["industry_mean"].loc[held.index] = held[INDUSTRY_COL].map(means).fillna(y.mean())
        X = _features(tr, sector)
        numeric = list(X.columns.drop(INDUSTRY_COL))
        fit = make_pipeline(make_preprocessor(numeric, [INDUSTRY_COL]), LinearRegression())
        fit.fit(X, y)
        predictions["sector_driver_linear"].loc[held.index] = fit.predict(_features(held, sector))
        slopes = zip(numeric, fit[-1].coef_[:len(numeric)])
        weights[sector] = dict(sorted(((k, float(v)) for k, v in slopes),
                                      key=lambda pair: abs(pair[1]), reverse=True))
    metrics = {name: regression_metrics(test[REGRESSION_TARGET], pred)
               for name, pred in predictions.items()}
    return metrics, weights


def driver_recovery(train, test):
    scores, weights = _evaluate(train, test)
    save_driver_weights(weights)
    folds = [_evaluate(train.iloc[tr], train.iloc[va])[0] for tr, va in company_group_splits(train)]
    return {
        "unit": "company-year",
        "test": scores, "cv": {name: summarize_folds([f[name] for f in folds]) for name in scores} if folds else {},
        "standardized_driver_coefficients": weights,
        "interpretation": "Positive control informed by the simulator equations. Coefficients fit on training companies.",
    }
