"""Revalue the demonstration book under user-selected simultaneous shocks.

Run the demo configuration first. Checkpoints must be trusted local project outputs.
The script reports surrogate mark-to-market and physical-unit Greeks; it is not a
return forecast, investment recommendation or a seasoned-note valuation engine.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from differential_ml.learning import Surrogate
from differential_ml.portfolio import Position, aggregate

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default="results/final")
    parser.add_argument("--spots", nargs=3, type=float, default=[100, 100, 100])
    parser.add_argument("--vol", type=float, default=0.25)
    parser.add_argument("--rate", type=float, default=0.03)
    parser.add_argument("--method", choices=["standard", "differential"], default="differential")
    args = parser.parse_args()
    if min(*args.spots, args.vol) <= 0:
        parser.error("spots and volatility must be positive")
    torch.set_num_threads(1)
    output = Path(args.results)
    config = json.loads((output / "run.json").read_text())["config"]
    models = {}
    positions = [
        Position("Vanilla call", "vanilla_d1", 10, 1, (0,)),
        Position("Arithmetic basket call", "arithmetic_d3", -7),
        Position("Geometric basket call", "geometric_d3", 4),
        Position("Worst-of put", "worst_d3", 5, 100),
        Position("Autocallable note", "autocallable_d3", -6),
    ]
    for p in positions:
        filename = (
            f"{p.case}_{args.method}_seed{config['seeds'][0]}_n{max(config['train_sizes'])}.pt"
        )
        models[p.case] = Surrogate.load(output / "models" / filename)

    def evaluator(p, state):
        y, g = models[p.case].predict(state[None, :])
        return y[0], g[0]

    state = np.r_[args.spots, args.vol, args.rate]
    value, gradient, attribution = aggregate(positions, state, evaluator)
    base, _, _ = aggregate(positions, np.array([100, 100, 100, 0.25, 0.03]), evaluator)
    print(
        json.dumps(
            {
                "state": state.tolist(),
                "value": float(value),
                "pnl_from_base": float(value - base),
                "deltas": gradient[:3].tolist(),
                "vega_per_1pct": float(gradient[-2] * 0.01),
                "rho_per_1bp": float(gradient[-1] * 0.0001),
                "attribution": attribution,
                "status": "Approximate; autocallable LR-trained risk is experimental.",
            },
            indent=2,
        )
    )
