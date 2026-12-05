from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "raw"
RESULTS_DIR = ROOT / "results"

FULL_DATA = DATA_DIR / "sector_company_year.csv"
FEATURE_DICTIONARY = ROOT / "data" / "feature_dictionary.csv"
# Kept on disk for reference. The modeling pipeline does not read it.
LEGACY_KAGGLE_DATA = DATA_DIR / "carbon_emission.csv"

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
# Linear models are also fit inside these two sectors so their drivers can differ.
CONTRAST_SECTORS = (MANUFACTURING_SECTOR, RETAIL_SECTOR)

SCOPE1_COL = "Scope1_tCO2e"
SCOPE2_COL = "Scope2_tCO2e"
OPERATIONAL_COL = "Operational_tCO2e"
INTENSITY_COL = "Emissions_Intensity"
REVENUE_COL = "Revenue_USD_Millions"

REGRESSION_TARGET = "Log_Intensity_Vs_Sector"
CLASSIFICATION_TARGET = "High_Emitter_Flag"

# Scopes and intensity are the ingredients of the targets. Never model inputs.
LEAKAGE_COLS = [
    SCOPE1_COL,
    SCOPE2_COL,
    OPERATIONAL_COL,
    INTENSITY_COL,
    REGRESSION_TARGET,
    CLASSIFICATION_TARGET,
]

# Identifiers: used for grouping and splitting, not as features.
# Date is the calendar day of the row. Reporting_Year stays a model feature.
ID_COLS = [COMPANY_COL, COMPANY_NAME_COL, DATE_COL]

# The single ordered list of model inputs. Groups are the organization the
# write-up uses; order inside a group is the column order in the CSV.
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

# Physical drivers removed from the disclosure set. Rates, targets, and
# workforce fields stay, because those are what a company can report without
# opening its meters.
DISCLOSURE_DROP_COLS = [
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
    "Fertilizer_kg_per_Ha",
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

# High_Emitter_Flag = 1 when intensity exceeds this quantile of training
# companies in the same sector.
HIGH_EMITTER_TRAIN_QUANTILE = 0.75

RANDOM_STATE = 42
TEST_COMPANY_FRACTION = 0.2
CV_FOLDS = 5

# Decision-tree hyperparameters are chosen by grouped cross-validation over this grid.
TREE_PARAM_GRID = {
    "max_depth": [3, 5, 8, 12],
    "min_samples_leaf": [5, 20, 50],
}

# Fit each bootstrap tree on a draw of 10% of training rows in the daily panel.
FOREST_SAMPLE_FRACTION = 0.10
C_GRID = [0.1, 1.0, 10.0]
TREE_SEARCH_MAX_ROWS = 25000

FOREST_N_ESTIMATORS = 200
FOREST_MIN_SAMPLES_LEAF = 5

# RBF SVM training time grows quadratically, so the fit and its cross-validation
# each use a row subsample once the training set is larger than this.
SVM_CV_MAX_ROWS = 5000

PERMUTATION_REPEATS = 5

# Illustrative cost: missing a high-emitter company-day costs more than a false alarm.
COST_FN_WEIGHT = 5
COST_FP_WEIGHT = 1

# Temporal check: train on years before this one, test on this year onward.
TIME_SPLIT_TEST_START_YEAR = 2023

DATASET_SEED = 42
COMPANIES_PER_INDUSTRY = 8
DATASET_YEARS = (2020, 2021, 2022, 2023, 2024)


def operational_feature_names() -> list[str]:
    names = [column for group in FEATURE_GROUPS.values() for column in group]
    if len(names) != len(set(names)):
        raise ValueError("FEATURE_GROUPS contains a duplicated column.")
    return names
