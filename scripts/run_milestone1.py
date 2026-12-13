"""Run from repository root after editable installation."""

import argparse
import json

from differential_ml.benchmark import run_benchmark

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/milestone1.json")
    parser.add_argument("--output", default="results/milestone1")
    args = parser.parse_args()
    summary = run_benchmark(args.config, args.output)
    print(
        json.dumps(
            {
                key: summary[key]
                for key in (
                    "base_analytic_price",
                    "price_rmse_across_test_states",
                    "test_state_count",
                    "mc_paths_per_test_state",
                    "mc_seconds_all_test_states",
                )
            },
            indent=2,
        )
    )
