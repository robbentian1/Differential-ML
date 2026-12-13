"""Saved numerical estimator validation, independent of neural-network tests."""

from time import perf_counter

import numpy as np
import torch

from differential_ml.experiments import make_cases, write_csv, write_json
from differential_ml.gbm import black_scholes
from differential_ml.labels import finite_difference_paths, path_labels


def validate_greeks(root, output, n_paths=131072, seed=71923):
    """Compare LR with paired CRN bump estimates at ordinary and boundary states.

    Finite differences are finite-bump references, not exact derivatives. Paired
    difference SE accounts for estimator correlation. Two bump sizes expose
    finite-bump sensitivity; neither is used to tune a learning hyperparameter.
    """
    output.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    vanilla, autocall = make_cases(["vanilla_d1", "autocallable_d3"], root)
    rows = []
    for method in ("pathwise", "lr"):
        state = np.array([100, 0.25, 0.03])
        noise = np.random.default_rng(seed).normal(size=(n_paths, 1, 1))
        y, g = path_labels(
            vanilla.model, vanilla.product, np.tile(state, (n_paths, 1)), noise, method
        )
        exact = black_scholes(100, 100, 0.25, 1, 0.03, 0.01)
        for column, name in enumerate(["delta_0", "vega", "rho"]):
            truth = float(exact[["delta", "vega", "rho"][column]])
            se = float(g[:, column].std(ddof=1) / np.sqrt(n_paths))
            assert abs(g[:, column].mean() - truth) < 6 * se
            rows.append(
                dict(
                    product="vanilla",
                    region="ATM",
                    estimator=method,
                    greek=name,
                    bump_scale=0.0,
                    estimate=float(g[:, column].mean()),
                    estimator_se=se,
                    reference=truth,
                    reference_se=0.0,
                    paired_difference_se=se,
                    difference=float(g[:, column].mean() - truth),
                )
            )
    cases = {
        "ordinary": [95, 100, 105, 0.25, 0.03],
        "near_coupon": [70, 76, 82, 0.25, 0.03],
        "near_knock_in": [60, 66, 72, 0.25, 0.03],
        "near_autocall": [100, 104, 108, 0.25, 0.03],
        "stress": [65, 70, 75, 0.45, 0.03],
    }
    for region_index, (region, state) in enumerate(cases.items()):
        state = np.asarray(state, dtype=float)
        noise = np.random.default_rng(seed + 100 + region_index).normal(size=(n_paths, 4, 3))
        _, g = path_labels(autocall.model, autocall.product, np.tile(state, (n_paths, 1)), noise)
        for scale in (1.0, 0.5):
            bumps = scale * np.array([1, 1, 1, 0.004, 0.001])
            fd = finite_difference_paths(autocall.model, autocall.product, state, noise, bumps)
            difference = g - fd
            for j, name in enumerate(["delta_0", "delta_1", "delta_2", "vega", "rho"]):
                paired = float(difference[:, j].std(ddof=1) / np.sqrt(n_paths))
                mean_difference = float(difference[:, j].mean())
                # Loose regression gate admits the independently quantified bump bias/noise.
                if abs(mean_difference) > 6 * paired + 0.02:
                    raise AssertionError(f"LR/CRN validation failed: {region} {name}")
                rows.append(
                    dict(
                        product="autocallable",
                        region=region,
                        estimator="lr",
                        greek=name,
                        bump_scale=scale,
                        estimate=float(g[:, j].mean()),
                        estimator_se=float(g[:, j].std(ddof=1) / np.sqrt(n_paths)),
                        reference=float(fd[:, j].mean()),
                        reference_se=float(fd[:, j].std(ddof=1) / np.sqrt(n_paths)),
                        paired_difference_se=paired,
                        difference=mean_difference,
                    )
                )
    write_csv(output / "greek_validation.csv", rows)
    write_json(
        output / "greek_validation_summary.json",
        {
            "n_paths_per_state": n_paths,
            "seed": seed,
            "seconds": perf_counter() - start,
            "regions": list(cases),
            "bump_sizes": {"full": [1, 1, 1, 0.004, 0.001], "half": [0.5, 0.5, 0.5, 0.002, 0.0005]},
            "method": (
                "full discrete-path LR scores with deterministic final-principal control variate"
            ),
            "caution": (
                "Agreement within paired sampling tolerance is numerical evidence, "
                "not a proof of low-variance Greeks at all states."
            ),
            "max_paired_standardized_difference": max(
                abs(r["difference"]) / r["paired_difference_se"]
                for r in rows
                if r["paired_difference_se"] > 0
            ),
            "torch_threads": torch.get_num_threads(),
        },
    )
    return rows
