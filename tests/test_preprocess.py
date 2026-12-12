from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from src.config import (
    ANNUAL_INTENSITY_COL,
    CALENDAR_FEATURES,
    CLASSIFICATION_TARGET,
    COMPANIES_PER_INDUSTRY,
    COMPANY_COL,
    DATASET_YEARS,
    DATE_COL,
    DISCLOSURE_DROP_COLS,
    FEATURE_DICTIONARY,
    FEATURE_SET_DISCLOSURE,
    FEATURE_SET_OPERATIONAL,
    FEATURE_SETS,
    FULL_DATA,
    ID_COLS,
    INDUSTRY_COL,
    INTENSITY_COL,
    LEAKAGE_COLS,
    MANUFACTURING_SECTOR,
    MIN_OPERATIONAL_FEATURES,
    OPERATIONAL_COL,
    PHYSICAL_QUANTITY_UNITS,
    REGRESSION_TARGET,
    RETAIL_SECTOR,
    REVENUE_COL,
    SECTOR_COL,
    YEAR_COL,
    operational_feature_names,
)
from src.dataset import (
    ANNUAL_QUANTITY_SHOCK_SIGMA,
    INDUSTRY_BY_SECTOR,
    _round_significant,
    _shock_drivers,
    build_dataset,
    feature_signal,
    feature_units,
)
from src.dataset_io import feature_dictionary_frame
from src.dataset_validation import IDENTITY_RTOL, _assert_complete_calendar, validate_dataset
from src.features import add_probe_features, probe_names, unit_aware
from src.load_data import load_dataset
from src.preprocess import (
    add_sector_relative_targets,
    clean_data,
    company_train_test_split,
    feature_columns,
    make_model_pipeline,
    sector_baselines,
)


@pytest.mark.parametrize("feature_set", FEATURE_SETS)
def test_no_leakage_or_id_columns_in_features(df, feature_set):
    labeled, _ = add_sector_relative_targets(df, df)
    cols = feature_columns(labeled, feature_set)
    assert not set(cols) & {*LEAKAGE_COLS, *ID_COLS}
    assert ANNUAL_INTENSITY_COL not in cols


def test_operational_features_are_the_grouped_list_plus_calendar(df):
    names = operational_feature_names()
    assert len(names) >= MIN_OPERATIONAL_FEATURES
    assert set(feature_columns(df, FEATURE_SET_OPERATIONAL)) == set(names) | set(CALENDAR_FEATURES)


def test_disclosure_set_drops_exactly_the_physical_quantities(df):
    operational = set(feature_columns(df, FEATURE_SET_OPERATIONAL))
    disclosure = set(feature_columns(df, FEATURE_SET_DISCLOSURE))
    assert operational - disclosure == set(DISCLOSURE_DROP_COLS)
    units = feature_units()
    physical = {c for c in operational_feature_names() if units[c] in PHYSICAL_QUANTITY_UNITS}
    assert set(DISCLOSURE_DROP_COLS) == physical
    assert "Fertilizer_kg_per_Ha" in disclosure  # a rate stays
    assert "Floor_Area_m2" not in disclosure  # a metered quantity goes


def test_unknown_feature_set_rejected(df):
    with pytest.raises(ValueError):
        feature_columns(df, "everything")


def test_experiment_columns_are_features_only_when_requested(df):
    probed = add_probe_features(df.head(50), 2, seed=0).assign(Intensity_Lag_1y=1.0)
    plain = feature_columns(probed, FEATURE_SET_OPERATIONAL)
    assert "Intensity_Lag_1y" not in plain and not set(probe_names(2)) & set(plain)
    extra = feature_columns(probed, FEATURE_SET_OPERATIONAL, ("Intensity_Lag_1y", *probe_names(2)))
    assert {"Intensity_Lag_1y", *probe_names(2)} <= set(extra)


def test_probe_features_are_constant_within_company(df):
    probed = add_probe_features(df, 3, seed=1)
    assert probed.groupby(COMPANY_COL)[probe_names(3)].nunique().max().max() == 1


def test_clean_data_fills_text(raw_df):
    raw = raw_df.copy()
    raw.loc[raw.index[0], "Assurance_Level"] = None
    out = clean_data(raw)
    assert out["Assurance_Level"].iloc[0] == "Unknown"
    assert not out["Assurance_Level"].isna().any()


def test_clean_data_requires_emissions_and_company(raw_df):
    with pytest.raises(ValueError, match="Operational_tCO2e"):
        clean_data(raw_df.drop(columns=[OPERATIONAL_COL]))
    with pytest.raises(ValueError, match="Company_ID"):
        clean_data(raw_df.drop(columns=[COMPANY_COL]))


def test_clean_data_rejects_a_stale_file_missing_features(raw_df):
    with pytest.raises(ValueError, match="missing registered features.*Fuel_Consumption_GJ"):
        clean_data(raw_df.drop(columns=["Fuel_Consumption_GJ"]))


def test_clean_data_rejects_a_bad_year(raw_df):
    bad = raw_df.head(10).astype({YEAR_COL: object})
    bad.loc[bad.index[0], YEAR_COL] = "n/a"
    with pytest.raises(ValueError, match="whole-number year"):
        clean_data(bad)


def test_annual_intensity_is_that_years_emissions_over_revenue(df):
    one = df[(df[COMPANY_COL] == df[COMPANY_COL].iloc[0]) & (df[YEAR_COL] == 2022)]
    expected = one[OPERATIONAL_COL].sum() / one[REVENUE_COL].iloc[0]
    assert one[ANNUAL_INTENSITY_COL].nunique() == 1
    assert one[ANNUAL_INTENSITY_COL].iloc[0] == pytest.approx(expected, rel=1e-3)


def test_calendar_features(df):
    dates = pd.to_datetime(df[DATE_COL])
    assert (df["Is_Weekend"] == (dates.dt.day_of_week >= 5)).all()
    assert np.allclose(df["Season_Sin"] ** 2 + df["Season_Cos"] ** 2, 1.0)


def test_split_holds_out_whole_companies_in_every_sector(df):
    train, test = company_train_test_split(df)
    assert not set(train[COMPANY_COL]) & set(test[COMPANY_COL])
    assert len(train) + len(test) == len(df)
    assert set(train[SECTOR_COL]) == set(test[SECTOR_COL]) == set(df[SECTOR_COL])


def test_split_spreads_test_companies_across_industries(df):
    _, test = company_train_test_split(df)
    per_industry = test.groupby([SECTOR_COL, INDUSTRY_COL])[COMPANY_COL].nunique()
    spread = per_industry.groupby(level=0).agg(lambda s: s.max() - s.min())
    assert spread.max() <= 1
    assert per_industry.groupby(level=0).size().eq(3).all()


def test_small_split_still_holds_out_companies(df):
    few = df[df[COMPANY_COL].isin(df[COMPANY_COL].unique()[:3])]
    train, test = company_train_test_split(few)
    assert set(train[COMPANY_COL]).isdisjoint(test[COMPANY_COL])
    with pytest.raises(ValueError, match="at least two companies"):
        company_train_test_split(few[few[COMPANY_COL] == few[COMPANY_COL].iloc[0]])


def test_sector_quantiles_count_each_company_year_once():
    annual = pd.DataFrame({
        COMPANY_COL: ["A", "A", "B", "B"],
        YEAR_COL: [2023, 2024, 2023, 2024],
        SECTOR_COL: ["Retail"] * 4,
        ANNUAL_INTENSITY_COL: [10., 20., 30., 40.],
    })
    daily = annual.loc[annual.index.repeat([365, 366, 365, 366])]
    for frame in (annual, daily, daily.sample(frac=1, random_state=2)):
        baseline = sector_baselines(frame).loc["Retail"]
        assert baseline["median"] == pytest.approx(25)
        assert baseline["threshold"] == pytest.approx(32.5)
    held = annual.iloc[:1].assign(Company_ID="C", Annual_Intensity=31.)
    _, labeled = add_sector_relative_targets(daily, held)
    assert labeled[CLASSIFICATION_TARGET].item() == 0


def test_labels_use_training_company_years_inside_each_sector(df):
    train, test = company_train_test_split(df)
    train_l, test_l = add_sector_relative_targets(train, test)
    values = train.groupby([SECTOR_COL, COMPANY_COL, YEAR_COL])[ANNUAL_INTENSITY_COL].first()
    grouped = values.groupby(level=SECTOR_COL)
    baselines = pd.DataFrame({"median": grouped.median(), "threshold": grouped.quantile(0.75)})
    for sector, sub in train_l.groupby(SECTOR_COL):
        threshold = baselines.loc[sector, "threshold"]
        assert (sub[CLASSIFICATION_TARGET] == (sub[ANNUAL_INTENSITY_COL] > threshold).astype(int)).all()
        expected = np.log(sub[ANNUAL_INTENSITY_COL]) - np.log(baselines.loc[sector, "median"])
        assert np.allclose(sub[REGRESSION_TARGET], expected)
    expected_test = np.log(test[ANNUAL_INTENSITY_COL]) - np.log(test[SECTOR_COL].map(baselines["median"]))
    assert np.allclose(test_l[REGRESSION_TARGET], expected_test)

    inflated = test.copy()
    inflated[ANNUAL_INTENSITY_COL] = inflated[ANNUAL_INTENSITY_COL] * 100
    _, inflated_labels = add_sector_relative_targets(train, inflated)
    assert inflated_labels[CLASSIFICATION_TARGET].mean() > 0.95


def test_targets_do_not_flip_between_weekdays_and_weekends(df):
    labeled, _ = add_sector_relative_targets(df, df)
    per_year = labeled.groupby([COMPANY_COL, YEAR_COL])[[REGRESSION_TARGET, CLASSIFICATION_TARGET]].nunique()
    assert per_year.max().max() == 1
    mills = labeled[labeled[SECTOR_COL] == MANUFACTURING_SECTOR]
    rates = mills.groupby("Is_Weekend")[CLASSIFICATION_TARGET].mean()
    assert abs(rates[0] - rates[1]) < 0.01


def test_linear_pipelines_get_a_full_rank_design(df):
    pipe = make_model_pipeline(df, FEATURE_SET_OPERATIONAL, LinearRegression())
    _, encoder, columns = pipe.named_steps["prep"].transformers[1]
    assert SECTOR_COL not in columns and INDUSTRY_COL in columns
    assert encoder.named_steps["onehot"].drop == "first"


def test_unit_aware_transform_uses_dictionary_units(df):
    out = unit_aware(df[feature_columns(df, FEATURE_SET_OPERATIONAL)].head(20))
    assert "Fuel_Consumption_GJ_per_revenue" in out and "Vehicle_Km_per_revenue" in out
    assert "Recordable_Injury_Rate_per_revenue" not in out  # a rate, not a quantity
    assert np.allclose(out["Fuel_Consumption_GJ"], np.log1p(df["Fuel_Consumption_GJ"].head(20)))


def test_each_company_year_covers_every_calendar_day(df):
    counts = df.groupby([COMPANY_COL, YEAR_COL])[DATE_COL].nunique()
    assert counts.min() >= 365
    assert df.groupby(COMPANY_COL)[SECTOR_COL].nunique().max() == 1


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
    sample = df.loc[df.index[df[fuel_col].gt(0)][:4]]
    rng = Mock(spec=np.random.Generator)
    rng.normal.side_effect = lambda loc, scale, size: np.full(
        size, 0.1 if scale == ANNUAL_QUANTITY_SHOCK_SIGMA else 0.0
    )
    result = _shock_drivers(sample, rng)
    np.testing.assert_allclose(result[fuel_col], sample[fuel_col] * np.exp(0.1))


def test_round_significant_handles_signs_and_zero():
    out = _round_significant(np.array([0.0, -0.012346, 123456.0, 9.99951]))
    assert out.tolist() == [0.0, -0.01235, 123500.0, 10.0]
    with pytest.raises(ValueError):
        _round_significant(np.array([np.nan]))


def test_feature_dictionary_marks_the_negative_control():
    signals = {name: feature_signal(name) for name in operational_feature_names()}
    counts = pd.Series(signals).value_counts().to_dict()
    assert counts == {"noise": 18, "driver": 22, "proxy": 18, "indirect": 2}
    for name in ("Company_Age_Years", "Supplier_Count", "RD_Share_of_Revenue", "Inventory_Turnover",
                 "Recordable_Injury_Rate", "Unionized_Workforce_Share", "Operating_Margin"):
        assert signals[name] == "proxy"


def test_unclassified_features_fail_explicitly(monkeypatch):
    monkeypatch.setattr("src.dataset.operational_feature_names", lambda: ["New_Field"])
    with pytest.raises(ValueError, match="Unclassified feature"):
        feature_signal("New_Field")


def test_stored_noise_is_company_constant(df):
    noise = [c for c in operational_feature_names() if feature_signal(c) == "noise"]
    assert df.groupby(COMPANY_COL)[noise].nunique().eq(1).all().all()


@pytest.mark.slow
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
    assert FULL_DATA.suffix == ".gz"
    saved = pd.read_csv(FULL_DATA)
    # Float output can differ in the last digit across CPUs, so compare to stored precision.
    pd.testing.assert_frame_equal(built.reset_index(drop=True), saved.reset_index(drop=True),
                                  check_dtype=False, rtol=1e-4, atol=1e-4)
    stored_intensity = saved[OPERATIONAL_COL] * np.where(
        pd.to_datetime(saved[DATE_COL]).dt.is_leap_year, 366, 365) / saved[REVENUE_COL]
    assert np.allclose(stored_intensity, saved[INTENSITY_COL], rtol=IDENTITY_RTOL, atol=0)
    dictionary = feature_dictionary_frame()
    pd.testing.assert_frame_equal(dictionary, pd.read_csv(FEATURE_DICTIONARY))
    assert set(dictionary["column"]) == set(saved.columns)
    assert set(dictionary.loc[dictionary["role"] == "feature", "column"]) == set(operational_feature_names())
    loaded = clean_data(load_dataset())
    retail = loaded[loaded[SECTOR_COL] == RETAIL_SECTOR]
    manufacturing_tonnes = loaded.loc[loaded[SECTOR_COL] == MANUFACTURING_SECTOR, OPERATIONAL_COL].median()
    retail_cut = retail[INTENSITY_COL].quantile(0.75)
    comparable = retail[(retail[INTENSITY_COL] > retail_cut) & (retail[OPERATIONAL_COL] < manufacturing_tonnes)]
    assert not comparable.empty


def test_missing_dataset_raises(monkeypatch, tmp_path):
    monkeypatch.setattr("src.load_data.FULL_DATA", tmp_path / "missing.csv.gz")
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
