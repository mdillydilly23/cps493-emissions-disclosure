from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "raw"
RESULTS_DIR = ROOT / "results"

FULL_DATA = DATA_DIR / "carbon_emission.csv"
SAMPLE_DATA = DATA_DIR / "carbon_emission_sample.csv"

COMPANY_COL = "Company_ID"
DATE_COL = "Date"

REGRESSION_TARGET = "Carbon_Emission_tCO2e"
CLASSIFICATION_TARGET = "High_Emitter_Flag"

# Computed from the target in the source data (tax = emissions x a rate between
# 20 and 50 USD/t on every row), so using it as a feature leaks the answer.
TARGET_DERIVED_COLS = ["Carbon_Tax_USD"]

# Never used as model inputs, in any feature set.
LEAKAGE_COLS = [
    REGRESSION_TARGET,
    CLASSIFICATION_TARGET,
    *TARGET_DERIVED_COLS,
]

# Identifiers: used for grouping and splitting, not as features.
ID_COLS = [COMPANY_COL, DATE_COL]

# Removed for the harder "disclosure" feature set (direct energy measurements).
DISCLOSURE_DROP_COLS = [
    "Total_Energy_Consumption_kWh",
    "Renewable_Energy_Consumption_kWh",
    "NonRenewable_Energy_Consumption_kWh",
    "Energy_Cost_USD",
]

FEATURE_SET_OPERATIONAL = "operational"
FEATURE_SET_DISCLOSURE = "disclosure"
FEATURE_SETS = (FEATURE_SET_OPERATIONAL, FEATURE_SET_DISCLOSURE)

# High_Emitter_Flag = 1 when emissions exceed this quantile on the training split.
HIGH_EMITTER_TRAIN_QUANTILE = 0.75

RANDOM_STATE = 42
TEST_COMPANY_FRACTION = 0.2
CV_FOLDS = 5

# Decision-tree hyperparameters are chosen by grouped cross-validation over this grid.
TREE_PARAM_GRID = {
    "max_depth": [3, 5, 8, 12],
    "min_samples_leaf": [5, 20, 50],
}

FOREST_N_ESTIMATORS = 200
FOREST_MIN_SAMPLES_LEAF = 5

# RBF SVM training time grows quadratically, so its cross-validation uses a row subsample.
SVM_CV_MAX_ROWS = 5000

PERMUTATION_REPEATS = 5

# Illustrative cost: missing a high-emitter day weighted higher than a false alarm.
COST_FN_WEIGHT = 5
COST_FP_WEIGHT = 1

# Temporal check: train on months before this one, test on this month onward.
TIME_SPLIT_TEST_START_MONTH = 11
LAG_DAYS = (1, 7)
ROLLING_WINDOW_DAYS = 7
