"""Build figures, result summaries and the report from saved experimental evidence."""

import argparse
import os
from pathlib import Path

from differential_ml.reporting import build_materials

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default="results/final")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    os.environ.setdefault("MPLCONFIGDIR", str(root / ".cache/matplotlib"))
    build_materials(Path(args.results), root)
    print("Built figures, tables, docs/final_report.md and output/pdf/final_report.pdf")
