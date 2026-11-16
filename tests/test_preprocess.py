import numpy as np
import pandas as pd
import pytest

from src.config import (
    CLASSIFICATION_TARGET,
    COMPANY_COL,
    DATE_COL,
    DISCLOSURE_DROP_COLS,
    FEATURE_SET_DISCLOSURE,
    FEATURE_SET_OPERATIONAL,
    FEATURE_SETS,
    LEAKAGE_COLS,
    REGRESSION_TARGET,
    SAMPLE_DATA,
)
from src.load_data import load_dataset
from src.preprocess import (
    add_high_emitter_labels,
    clean_data,
    company_train_test_split,
    feature_columns,
    high_emitter_threshold,
)


@pytest.mark.parametrize("feature_set", FEATURE_SETS)
def test_no_leakage_or_id_columns_in_features(df, feature_set):
    labeled, _ = add_high_emitter_labels(df, df)
    cols = feature_columns(labeled, feature_set)
    assert not set(cols) & {*LEAKAGE_COLS, COMPANY_COL, DATE_COL}
    assert "Carbon_Tax_USD" not in cols


def test_disclosure_set_drops_energy_columns(df):
    operational = set(feature_columns(df, FEATURE_SET_OPERATIONAL))
    disclosure = set(feature_columns(df, FEATURE_SET_DISCLOSURE))
    assert operational - disclosure == set(DISCLOSURE_DROP_COLS)


def test_unknown_feature_set_rejected(df):
    with pytest.raises(ValueError):
        feature_columns(df, "everything")


def test_clean_data_adds_date_parts_and_fills_text(raw_df):
    raw = raw_df.copy()
    raw.loc[raw.index[0], "Supply_Chain_Transport_Mode"] = None
    out = clean_data(raw)
    assert {"Year", "Month"} <= set(out.columns)
    assert pd.api.types.is_datetime64_any_dtype(out[DATE_COL])
    assert out["Supply_Chain_Transport_Mode"].iloc[0] == "Unknown"
    assert not out["Supply_Chain_Transport_Mode"].isna().any()


def test_clean_data_requires_target(raw_df):
    with pytest.raises(ValueError):
        clean_data(raw_df.drop(columns=[REGRESSION_TARGET]))


def test_split_holds_out_whole_companies(df):
    train, test = company_train_test_split(df)
    assert not set(train[COMPANY_COL]) & set(test[COMPANY_COL])
    assert len(train) + len(test) == len(df)


def test_split_warns_when_too_few_companies(df):
    few = df[df[COMPANY_COL].isin(df[COMPANY_COL].unique()[:3])]
    with pytest.warns(UserWarning, match="random row split"):
        company_train_test_split(few)


def test_label_threshold_comes_from_training_split_only(df):
    train, test = company_train_test_split(df)
    inflated = test.assign(**{REGRESSION_TARGET: test[REGRESSION_TARGET] * 100})
    train_l, test_l = add_high_emitter_labels(train, inflated)
    threshold = high_emitter_threshold(train[REGRESSION_TARGET])
    assert np.isclose(train_l[CLASSIFICATION_TARGET].mean(), 0.25, atol=0.01)
    expected = (inflated[REGRESSION_TARGET] > threshold).astype(int)
    assert (test_l[CLASSIFICATION_TARGET] == expected).all()


def test_bundled_sample_loads_and_cleans(monkeypatch):
    monkeypatch.setattr("src.load_data.FULL_DATA", SAMPLE_DATA.with_name("missing.csv"))
    sample = clean_data(load_dataset())
    assert REGRESSION_TARGET in sample.columns
    assert not set(feature_columns(sample, FEATURE_SET_OPERATIONAL)) & set(LEAKAGE_COLS)
