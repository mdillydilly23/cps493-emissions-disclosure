from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from src.config import (
    CLASSIFICATION_TARGET,
    COMPANY_COL,
    COMPANIES_PER_INDUSTRY,
    DATASET_YEARS,
    DATE_COL,
    DISCLOSURE_DROP_COLS,
    FEATURE_DICTIONARY,
    FEATURE_SET_DISCLOSURE,
    FEATURE_SET_OPERATIONAL,
    FEATURE_SETS,
    FULL_DATA,
    ID_COLS,
    INTENSITY_COL,
    LEAKAGE_COLS,
    MANUFACTURING_SECTOR,
    MIN_OPERATIONAL_FEATURES,
    OPERATIONAL_COL,
    REGRESSION_TARGET,
    RETAIL_SECTOR,
    SECTOR_COL,
    YEAR_COL,
    operational_feature_names,
)
from src.dataset import (
    INDUSTRY_BY_SECTOR,
    _assert_complete_calendar,
    _shock_drivers,
    build_dataset,
    feature_dictionary_frame,
    validate_dataset,
)
from src.load_data import load_dataset
from src.preprocess import (
    add_sector_relative_targets,
    clean_data,
    company_train_test_split,
    feature_columns,
    sector_baselines,
)


@pytest.mark.parametrize("feature_set", FEATURE_SETS)
def test_no_leakage_or_id_columns_in_features(df, feature_set):
    labeled, _ = add_sector_relative_targets(df, df)
    cols = feature_columns(labeled, feature_set)
    assert not set(cols) & {*LEAKAGE_COLS, *ID_COLS}
    assert INTENSITY_COL not in cols
    assert OPERATIONAL_COL not in cols


def test_operational_features_are_the_grouped_list(df):
    names = operational_feature_names()
    assert len(names) >= MIN_OPERATIONAL_FEATURES
    assert len(names) == len(set(names))
    assert set(feature_columns(df, FEATURE_SET_OPERATIONAL)) == set(names)


def test_disclosure_set_drops_physical_drivers(df):
    operational = set(feature_columns(df, FEATURE_SET_OPERATIONAL))
    disclosure = set(feature_columns(df, FEATURE_SET_DISCLOSURE))
    assert operational - disclosure == set(DISCLOSURE_DROP_COLS)
    assert {"Water_Withdrawal_m3", "Waste_Generated_Tonnes"} <= operational - disclosure


def test_unknown_feature_set_rejected(df):
    with pytest.raises(ValueError):
        feature_columns(df, "everything")


def test_clean_data_fills_text(raw_df):
    raw = raw_df.copy()
    raw.loc[raw.index[0], "Assurance_Level"] = None
    out = clean_data(raw)
    assert out["Assurance_Level"].iloc[0] == "Unknown"
    assert not out["Assurance_Level"].isna().any()
    assert INTENSITY_COL in out.columns


def test_clean_data_requires_emissions(raw_df):
    with pytest.raises(ValueError):
        clean_data(raw_df.drop(columns=[OPERATIONAL_COL]))


def test_split_holds_out_whole_companies_in_every_sector(df):
    train, test = company_train_test_split(df)
    assert not set(train[COMPANY_COL]) & set(test[COMPANY_COL])
    assert len(train) + len(test) == len(df)
    assert set(train[SECTOR_COL]) == set(test[SECTOR_COL]) == set(df[SECTOR_COL])


def test_small_split_still_holds_out_companies(df):
    few = df[df[COMPANY_COL].isin(df[COMPANY_COL].unique()[:3])]
    train, test = company_train_test_split(few)
    assert set(train[COMPANY_COL]).isdisjoint(test[COMPANY_COL])
    with pytest.raises(ValueError, match="at least two companies"):
        company_train_test_split(few[few[COMPANY_COL] == few[COMPANY_COL].iloc[0]])


def test_labels_use_training_companies_inside_each_sector(df):
    train, test = company_train_test_split(df)
    train_l, test_l = add_sector_relative_targets(train, test)
    baselines = sector_baselines(train)
    for sector, sub in train_l.groupby(SECTOR_COL):
        threshold = baselines.loc[sector, "threshold"]
        assert (sub[CLASSIFICATION_TARGET] == (sub[INTENSITY_COL] > threshold).astype(int)).all()
        median = baselines.loc[sector, "median"]
        expected = np.log(sub[INTENSITY_COL]) - np.log(median)
        assert np.allclose(sub[REGRESSION_TARGET], expected)

    expected_test = np.log(test[INTENSITY_COL]) - np.log(test[SECTOR_COL].map(baselines["median"]))
    assert np.allclose(test_l[REGRESSION_TARGET], expected_test)

    inflated = test.copy()
    inflated[INTENSITY_COL] = inflated[INTENSITY_COL] * 100
    _, inflated_labels = add_sector_relative_targets(train, inflated)
    assert inflated_labels[CLASSIFICATION_TARGET].mean() > 0.95


def test_each_company_year_covers_every_calendar_day(df):
    counts = df.groupby([COMPANY_COL, "Reporting_Year"])[DATE_COL].nunique()
    assert counts.min() >= 365
    assert df.groupby(COMPANY_COL)["Sector"].nunique().max() == 1


def test_calendar_validation_counts_days_with_mixed_times():
    days = pd.date_range("2024-01-01", "2024-12-31", freq="D")
    frame = pd.DataFrame({COMPANY_COL: "A", YEAR_COL: 2024, DATE_COL: days.strftime("%Y-%m-%d")})
    frame.loc[0, DATE_COL] = "2024-01-01 12:00:00"
    assert _assert_complete_calendar(frame) == 366

    frame.loc[365, DATE_COL] = "2024-12-30 01:00:00"
    with pytest.raises(ValueError, match="365 distinct dates.*expected 366 calendar days"):
        _assert_complete_calendar(frame)


def test_fuel_gets_one_annual_quantity_shock(df):
    fuel_col = "Fuel_Consumption_GJ"
    fuel_rows = df.index[df[fuel_col].gt(0)]
    sample = df.loc[fuel_rows[:4]]
    rng = Mock(spec=np.random.Generator)
    rng.normal.side_effect = lambda loc, scale, size: np.full(size, 0.1 if scale == 0.22 else 0.0)

    result = _shock_drivers(sample, rng)

    np.testing.assert_allclose(result[fuel_col], sample[fuel_col] * np.exp(0.1))


def test_dataset_file_matches_generator_and_dictionary():
    built = build_dataset()
    summary = validate_dataset(built)
    assert summary["n_features"] >= MIN_OPERATIONAL_FEATURES
    assert summary["manufacturing_to_retail_intensity_ratio"] >= 10
    expected_days = sum(len(pd.date_range(f"{year}-01-01", f"{year}-12-31")) for year in DATASET_YEARS)
    expected_companies = COMPANIES_PER_INDUSTRY * sum(len(names) for names in INDUSTRY_BY_SECTOR.values())
    assert summary["n_companies"] == expected_companies
    assert summary["n_days"] == expected_days
    assert summary["n_rows"] == expected_companies * expected_days
    saved = pd.read_csv(FULL_DATA)
    assert saved.groupby(COMPANY_COL)[DATE_COL].nunique().eq(expected_days).all()
    pd.testing.assert_frame_equal(
        built.reset_index(drop=True),
        saved.reset_index(drop=True),
        check_dtype=False,
        rtol=1e-4,
        atol=1e-4,
    )
    dictionary = feature_dictionary_frame()
    pd.testing.assert_frame_equal(dictionary, pd.read_csv(FEATURE_DICTIONARY))
    assert set(dictionary["column"]) == set(saved.columns)
    assert set(dictionary.loc[dictionary["role"] == "feature", "column"]) == set(
        operational_feature_names()
    )
    loaded = clean_data(load_dataset())
    retail = loaded[loaded[SECTOR_COL] == RETAIL_SECTOR]
    manufacturing_tonnes = loaded.loc[
        loaded[SECTOR_COL] == MANUFACTURING_SECTOR, OPERATIONAL_COL
    ].median()
    retail_cut = retail[INTENSITY_COL].quantile(0.75)
    comparable = retail[
        (retail[INTENSITY_COL] > retail_cut) & (retail[OPERATIONAL_COL] < manufacturing_tonnes)
    ]
    assert not comparable.empty


def test_missing_dataset_raises(monkeypatch, tmp_path):
    monkeypatch.setattr("src.load_data.FULL_DATA", tmp_path / "missing.csv")
    with pytest.raises(FileNotFoundError):
        load_dataset()


def test_feature_sets_ignore_unregistered_columns(df):
    extra = df.head(2).assign(Accidentally_Exported_Label=[0, 1])
    for feature_set in FEATURE_SETS:
        assert "Accidentally_Exported_Label" not in feature_columns(extra, feature_set)


def test_missing_intensity_cannot_be_labeled_negative(raw_df):
    invalid = raw_df.head(1).copy()
    invalid[INTENSITY_COL] = np.nan
    with pytest.raises(ValueError, match="Emissions_Intensity"):
        clean_data(invalid)
