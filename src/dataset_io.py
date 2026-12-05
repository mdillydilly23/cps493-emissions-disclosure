"""Write the company-day file and its feature dictionary."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    ANNUAL_INTENSITY_COL,
    CLASSIFICATION_TARGET,
    FEATURE_DICTIONARY,
    FEATURE_GROUPS,
    FULL_DATA,
    ID_COLS,
    LEAKAGE_COLS,
    REGRESSION_TARGET,
    SECTORS,
    operational_feature_names,
)
from src.dataset import _DETAILS, ZERO_OUTSIDE, feature_signal

# Leakage columns built in preprocessing rather than stored in the CSV.
DERIVED_LABELS = (ANNUAL_INTENSITY_COL, REGRESSION_TARGET, CLASSIFICATION_TARGET)


def _applies_to(name: str) -> str:
    allowed = ZERO_OUTSIDE.get(name)
    if allowed is None:
        return "All"
    return "; ".join(sector for sector in SECTORS if sector in allowed)


def feature_dictionary_frame() -> pd.DataFrame:
    # The targets and the company-year intensity are computed in preprocessing, so
    # they are not columns of the CSV. Scope totals and daily intensity are stored.
    known = (set(ID_COLS) | set(operational_feature_names()) | set(LEAKAGE_COLS)) - set(DERIVED_LABELS)
    if set(_DETAILS) != known:
        missing = known - set(_DETAILS)
        extra = set(_DETAILS) - known
        raise ValueError(f"Feature dictionary drift. Missing {missing}. Extra {extra}.")
    group_of = {
        column: group for group, columns in FEATURE_GROUPS.items() for column in columns
    }
    rows = []
    stored_labels = [column for column in LEAKAGE_COLS if column not in DERIVED_LABELS]
    ordered = [*ID_COLS, *operational_feature_names(), *stored_labels]
    for name in ordered:
        unit, description = _DETAILS[name]
        if name in ID_COLS:
            group, role = "identifier", "identifier"
        elif name in LEAKAGE_COLS:
            group, role = "label", "leakage"
        else:
            group, role = group_of[name], "feature"
        rows.append(
            {
                "column": name,
                "group": group,
                "unit": unit,
                "applies_to": _applies_to(name),
                "role": role,
                "signal": feature_signal(name),
                "description": description,
            }
        )
    return pd.DataFrame(rows)


def _format_number(value: float) -> str:
    if not np.isfinite(value):
        raise ValueError("Cannot write a non-finite dataset value.")
    if value == 0.0:
        return "0"
    return np.format_float_positional(float(value), unique=True, trim="-")


def _write_compact_csv(df: pd.DataFrame, path: Path) -> None:
    """Write floats with their shortest round-trip form so the daily file stays readable."""
    formatted = df.copy()
    for column in formatted.columns:
        if pd.api.types.is_float_dtype(formatted[column]):
            formatted[column] = [
                _format_number(value) for value in formatted[column].to_numpy(dtype=float)
            ]
    # mtime=0 keeps the gzip bytes identical across rebuilds.
    formatted.to_csv(path, index=False, compression={"method": "gzip", "mtime": 0, "compresslevel": 9})


def write_dataset(df: pd.DataFrame) -> None:
    FULL_DATA.parent.mkdir(parents=True, exist_ok=True)
    FEATURE_DICTIONARY.parent.mkdir(parents=True, exist_ok=True)
    _write_compact_csv(df, FULL_DATA)
    feature_dictionary_frame().to_csv(FEATURE_DICTIONARY, index=False)
