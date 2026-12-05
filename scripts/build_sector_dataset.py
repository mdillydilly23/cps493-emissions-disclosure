#!/usr/bin/env python3
"""Write the company-day teaching dataset and its feature dictionary."""

from src.config import FEATURE_DICTIONARY, FULL_DATA
from src.dataset import build_dataset
from src.dataset_io import write_dataset
from src.dataset_validation import validate_dataset


def main() -> None:
    frame = build_dataset()
    summary = validate_dataset(frame)
    write_dataset(frame)
    print(
        f"Wrote {FULL_DATA} ({int(summary['n_rows'])} rows, "
        f"{int(summary['n_companies'])} companies, {int(summary['n_days'])} days, "
        f"{int(summary['n_features'])} features)"
    )
    print(f"Wrote {FEATURE_DICTIONARY}")
    print(f"Max |correlation| {summary['max_abs_correlation']:.3f} ({summary['max_abs_correlation_pair']})")
    print(f"Manufacturing / retail intensity {summary['manufacturing_to_retail_intensity_ratio']:.1f}x")


if __name__ == "__main__":
    main()
