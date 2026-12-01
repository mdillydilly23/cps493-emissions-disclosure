#!/usr/bin/env python3
"""Write the company-day teaching dataset and its feature dictionary."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import FEATURE_DICTIONARY, FULL_DATA  # noqa: E402
from src.dataset import build_dataset, validate_dataset, write_dataset  # noqa: E402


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
    print(
        "Max |correlation| "
        f"{summary['max_abs_correlation']:.3f} ({summary['max_abs_correlation_pair']})"
    )
    print(
        "Manufacturing / retail intensity "
        f"{summary['manufacturing_to_retail_intensity_ratio']:.1f}x"
    )


if __name__ == "__main__":
    main()
