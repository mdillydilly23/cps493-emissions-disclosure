"""Export model scores, tuning evidence, and split sensitivity without refitting."""
import json

from src.config import RESULTS_DIR
from src.reporting import export_tables

if __name__ == "__main__":
    export_tables(json.loads((RESULTS_DIR / "model_comparison.json").read_text()), RESULTS_DIR)
    print(f"Wrote comparison tables to {RESULTS_DIR}")
