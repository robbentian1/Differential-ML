"""Run the complete independent research prototype from the repository root."""

import argparse
import os
from pathlib import Path
from time import perf_counter

import torch

from differential_ml.experiments import run_experiments, write_json
from differential_ml.extensions import run_extensions
from differential_ml.portfolio import portfolio_demo
from differential_ml.validation import validate_greeks

if __name__ == "__main__":
    job_start = perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/demo.json")
    parser.add_argument("--output", default="results/final")
    parser.add_argument("--skip-greek-validation", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(root / ".cache/matplotlib"))
    import json

    config = json.loads(Path(args.config).read_text())
    torch.set_num_threads(config["threads"])
    if not args.skip_greek_validation:
        validate_greeks(root, output, config["greek_validation_paths"])
        print("Greek estimator validation completed", flush=True)
    cases, selected, metrics = run_experiments(args.config, output, root)
    portfolio_demo(root, output, selected, config["portfolio_reference_paths"])
    run_extensions(output)
    write_json(
        output / "job.json",
        {
            "wall_seconds_all_computational_stages": perf_counter() - job_start,
            "scope": "Greek validation, training sweep, portfolio and optional-method checks; "
            "excludes material generation and notebook execution",
        },
    )
    print(f"Completed. Raw results: {output.resolve()}", flush=True)
