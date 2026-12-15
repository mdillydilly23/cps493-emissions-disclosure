"""Paths, feature registry, leakage rules, grids, and seeds shared by every module."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "raw"
RESULTS_DIR = ROOT / "results"

# Gzipped so the file stays far below GitHub's 100 MiB limit. pandas reads it directly.
FULL_DATA = DATA_DIR / "sector_company_year.csv.gz"
FEATURE_DICTIONARY = ROOT / "data" / "feature_dictionary.csv"

COMPANY_COL = "Company_ID"
COMPANY_NAME_COL = "Company_Name"
DATE_COL = "Date"
SECTOR_COL = "Sector"
INDUSTRY_COL = "Industry"
YEAR_COL = "Reporting_Year"

MANUFACTURING_SECTOR = "Heavy Manufacturing"
RETAIL_SECTOR = "Retail"
ENERGY_SECTOR = "Energy"
TRANSPORT_SECTOR = "Transport"
AGRICULTURE_SECTOR = "Agriculture"
IT_SECTOR = "Information Technology"
SECTORS = (
    MANUFACTURING_SECTOR,
    RETAIL_SECTOR,
    ENERGY_SECTOR,
    TRANSPORT_SECTOR,
    AGRICULTURE_SECTOR,
    IT_SECTOR,
)
# Within-company linear contrasts are fit inside these two sectors.
CONTRAST_SECTORS = (MANUFACTURING_SECTOR, RETAIL_SECTOR)

SCOPE1_COL = "Scope1_tCO2e"
SCOPE2_COL = "Scope2_tCO2e"
OPERATIONAL_COL = "Operational_tCO2e"
INTENSITY_COL = "Emissions_Intensity"
REVENUE_COL = "Revenue_USD_Millions"
# Company-year intensity: that year's scope 1 + 2 divided by that year's revenue.
# It is the mean of the daily annualized intensities, because revenue is annual.
ANNUAL_INTENSITY_COL = "Annual_Intensity"

REGRESSION_TARGET = "Log_Intensity_Vs_Sector"
CLASSIFICATION_TARGET = "High_Emitter_Flag"

# Scopes and intensities are the ingredients of the targets. Never model inputs.
LEAKAGE_COLS = [
    SCOPE1_COL,
    SCOPE2_COL,
    OPERATIONAL_COL,
    INTENSITY_COL,
    ANNUAL_INTENSITY_COL,
    REGRESSION_TARGET,
    CLASSIFICATION_TARGET,
]

# Identifiers: used for grouping and splitting, not as features.
ID_COLS = [COMPANY_COL, COMPANY_NAME_COL, DATE_COL]

# The single ordered list of stored model inputs. Order inside a group is the CSV order.
FEATURE_GROUPS: dict[str, list[str]] = {
    "context": [
        SECTOR_COL,
        INDUSTRY_COL,
        "Region",
        YEAR_COL,
        "Company_Age_Years",
        "Publicly_Listed",
    ],
    "scale": [
        REVENUE_COL,
        "Employees",
        "Total_Assets_USD_Millions",
        "Operating_Sites",
        "Floor_Area_m2",
    ],
    "energy": [
        "Purchased_Electricity_MWh",
        "Fuel_Consumption_GJ",
        "Renewable_Electricity_Share",
        "Onsite_Generation_MWh",
        "Grid_Emission_Factor_t_per_MWh",
        "Energy_Price_USD_per_MWh",
        "Steam_Purchased_GJ",
    ],
    "activity": [
        "Process_Throughput_Tonnes",
        "Thermal_Efficiency_Percent",
        "Material_Input_Tonnes",
        "Recycled_Input_Share",
        "Freight_Tonne_Km",
        "Road_Freight_Share",
        "Air_Freight_Share",
        "Vehicle_Km",
        "Average_Load_Factor",
        "Generation_MWh",
        "Fossil_Generation_Share",
        "Data_Center_IT_Load_MWh",
        "Power_Usage_Effectiveness",
        "Agricultural_Land_Ha",
        "Fertilizer_kg_per_Ha",
        "Livestock_Animal_Units",
    ],
    "logistics": [
        "Supplier_Count",
        "Average_Supplier_Distance_Km",
        "Inventory_Turnover",
        "Cold_Chain_Share",
    ],
    "management": [
        "Has_Science_Based_Target",
        "Target_Reduction_Percent",
        "Years_to_Target",
        "Assurance_Level",
        "Discloses_Scope3",
        "Strategy_Spend_Share_of_Revenue",
        "Internal_Carbon_Price_USD",
        "Board_Climate_Oversight",
    ],
    "workforce": [
        "Female_Management_Percent",
        "Recordable_Injury_Rate",
        "Training_Hours_per_Employee",
        "Voluntary_Turnover_Percent",
        "Unionized_Workforce_Share",
        "Local_Sourcing_Share",
    ],
    "financial": [
        "Operating_Margin",
        "Capex_Share_of_Revenue",
        "RD_Share_of_Revenue",
        "Debt_to_Assets",
        "Environmental_Capex_Share",
    ],
    "other_environment": [
        "Water_Withdrawal_m3",
        "Waste_Generated_Tonnes",
        "Waste_Recycled_Share",
    ],
}

# Derived from Date in preprocessing. Known in advance, so allowed in both feature sets.
CALENDAR_FEATURES = ["Is_Weekend", "Season_Sin", "Season_Cos"]

# Units of metered physical quantities (see data/feature_dictionary.csv).
PHYSICAL_QUANTITY_UNITS = frozenset(
    {"MWh", "GJ", "tonnes", "tonne-km", "vehicle-km", "m2", "m3", "hectares", "animal units"}
)
# Extensive quantities: amounts that grow with company size. The unit-aware
# transform takes log1p of these and adds log1p(amount / revenue).
EXTENSIVE_UNITS = PHYSICAL_QUANTITY_UNITS | {"people", "sites", "million USD"}

# Disclosure rule: drop every metered physical quantity (a column whose unit is in
# PHYSICAL_QUANTITY_UNITS). Keep rates, shares, ratios, categories, headcount,
# sites, and financial figures, which appear in annual and sustainability reports.
# tests/test_preprocess.py checks this list against the dictionary units.
DISCLOSURE_DROP_COLS = [
    "Floor_Area_m2",
    "Purchased_Electricity_MWh",
    "Fuel_Consumption_GJ",
    "Onsite_Generation_MWh",
    "Steam_Purchased_GJ",
    "Process_Throughput_Tonnes",
    "Material_Input_Tonnes",
    "Freight_Tonne_Km",
    "Vehicle_Km",
    "Generation_MWh",
    "Data_Center_IT_Load_MWh",
    "Agricultural_Land_Ha",
    "Livestock_Animal_Units",
    "Water_Withdrawal_m3",
    "Waste_Generated_Tonnes",
]

FEATURE_SET_OPERATIONAL = "operational"
FEATURE_SET_DISCLOSURE = "disclosure"
FEATURE_SETS = (FEATURE_SET_OPERATIONAL, FEATURE_SET_DISCLOSURE)

MIN_OPERATIONAL_FEATURES = 50
# Numeric model inputs must stay below this pairwise |correlation|.
MAX_FEATURE_CORRELATION = 0.90

# High_Emitter_Flag = 1 when company-year intensity exceeds this quantile of
# training company-years in the same sector.
HIGH_EMITTER_TRAIN_QUANTILE = 0.75

RANDOM_STATE = 42
TEST_COMPANY_FRACTION = 0.2
CV_FOLDS = 5

# Tree leaf sizes are fractions of the fitted rows, so they mean the same thing on
# the 25,000-row search sample and on the full panel. 0.01 is about one company.
TREE_PARAM_GRID = {
    "max_depth": [2, 3, 5, 8, None],
    "min_samples_leaf": [0.005, 0.01, 0.03, 0.08],
}
TREE_SEARCH_MAX_ROWS = 25000
C_GRID = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
RBF_PARAM_GRID = {"C": [1.0, 10.0, 100.0, 1000.0], "gamma": [0.0003, 0.001, 0.003, 0.01, 0.03]}
# Early stopping is off: sklearn's internal validation split is random rows, so the
# same companies sit on both sides. Iterations and leaves are tuned by company folds.
HGB_PARAM_GRID = {"max_leaf_nodes": [7, 31], "min_samples_leaf": [20, 2000]}
SECTOR_ALPHA_GRID = [0.0005, 0.002, 0.01, 0.03, 0.1, 0.3]
SECTOR_C_GRID = [0.01, 0.1, 1.0, 10.0]

# Fit each bootstrap tree on a draw of 10% of training rows in the daily panel.
FOREST_SAMPLE_FRACTION = 0.10
FOREST_N_ESTIMATORS = 200
FOREST_MIN_SAMPLES_LEAF = 5

# RBF SVM training time grows quadratically, so the fit and its cross-validation
# each use a row subsample once the training set is larger than this.
SVM_CV_MAX_ROWS = 5000

PERMUTATION_REPEATS = 5
# Random company-constant columns appended for the importance analysis. A feature
# whose importance does not beat every probe is indistinguishable from noise.
N_PROBE_FEATURES = 3

# Company-level bootstrap for confidence intervals on held-out scores.
BOOTSTRAP_DRAWS = 500
# Repeated company holdouts used to describe split-to-split variability.
REPEATED_SPLIT_SEEDS = tuple(range(42, 52))

# Illustrative cost: missing a high-emitter company-day costs more than a false alarm.
COST_FN_WEIGHT = 5
COST_FP_WEIGHT = 1

# Temporal check: train on years before this one, test on this year onward.
TIME_SPLIT_TEST_START_YEAR = 2023

# BLAS threads used by the run scripts. One thread makes linear-model results
# repeatable on a given machine; more threads change floating-point sums.
BLAS_THREADS = 1

# Independent model fits (cross-validation folds and search candidates) run on this
# many threads at once. Each fit is deterministic, so the count changes the run time
# only, never a result. Override with the EMISSIONS_JOBS environment variable.
PARALLEL_JOBS = max(1, int(os.environ.get("EMISSIONS_JOBS", os.cpu_count() or 1)))

DATASET_SEED = 42
COMPANIES_PER_INDUSTRY = 8
DATASET_YEARS = (2020, 2021, 2022, 2023, 2024)


def operational_feature_names() -> list[str]:
    names = [column for group in FEATURE_GROUPS.values() for column in group]
    if len(names) != len(set(names)):
        raise ValueError("FEATURE_GROUPS contains a duplicated column.")
    return names


def feature_group_of() -> dict[str, str]:
    groups = {column: group for group, columns in FEATURE_GROUPS.items() for column in columns}
    groups.update({column: "calendar" for column in CALENDAR_FEATURES})
    return groups
