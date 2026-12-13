"""Reproducible milestone-1 experiment; no training or paper-result substitution."""

import csv
import json
import platform
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from time import perf_counter

import numpy as np

from differential_ml.bachelier import BachelierBasket, bachelier_price, basket_price
from differential_ml.monte_carlo import monte_carlo_price
from differential_ml.simulation import simulate_terminal


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_benchmark(config_path: str | Path, output_dir: str | Path) -> dict:
    """Write independent-state accuracy, repeated-run convergence and provenance.

    State sampling and pricing shocks have different seed roots. Each state and
    repeat gets a spawned stream. Training data do not exist in this milestone.
    Timings are CPU wall times, including RNG/simulation/payoff/reduction for MC;
    analytic timings include only the vectorized pricing call. Neither is a
    neural-network runtime or a rigorous hardware performance benchmark.
    """
    config = json.loads(Path(config_path).read_text())
    if len({config[k] for k in ("state_seed", "mc_seed", "convergence_seed")}) != 3:
        raise ValueError("state, MC and convergence seed roots must be distinct")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    n_assets = len(config["weights"])
    rho = config["equicorrelation"]
    correlation = (1 - rho) * np.eye(n_assets) + rho * np.ones((n_assets, n_assets))
    model = BachelierBasket(config["weights"], config["volatilities"], correlation)
    initial = np.asarray(config["initial_forwards"], dtype=np.float64)
    strike, maturity = config["strike"], config["time_to_maturity"]
    discount = config["discount_factor"]
    states = simulate_terminal(
        model,
        initial,
        config["test_state_time"],
        config["n_test_states"],
        rng=np.random.default_rng(config["state_seed"]),
    )
    start = perf_counter()
    exact = basket_price(model, states, strike, maturity, discount_factor=discount)
    analytic_seconds = perf_counter() - start
    seeds = np.random.SeedSequence(config["mc_seed"]).spawn(len(states))
    state_rows = []
    for i, (state, seed) in enumerate(zip(states, seeds, strict=True)):
        start = perf_counter()
        estimate = monte_carlo_price(
            model,
            state,
            strike,
            maturity,
            config["n_paths_per_state"],
            rng=np.random.default_rng(seed),
            discount_factor=discount,
            batch_size=config["batch_size"],
        )
        seconds = perf_counter() - start
        low, high = estimate.confidence_interval()
        state_rows.append(
            {
                "state_id": i,
                **{f"forward_{j}": float(state[j]) for j in range(n_assets)},
                "basket_forward": float(state @ model.weights),
                "analytic_price": float(exact[i]),
                "mc_price": estimate.price,
                "standard_error": estimate.standard_error,
                "ci95_low": low,
                "ci95_high": high,
                "error": estimate.price - float(exact[i]),
                "n_paths": estimate.n_paths,
                "mc_seconds": seconds,
            }
        )

    base_exact = float(basket_price(model, initial, strike, maturity, discount_factor=discount))
    path_counts = config["path_counts"]
    n_repeats = config["n_repeats"]
    if n_repeats < 2 or len(path_counts) < 2:
        raise ValueError("convergence needs at least two sizes and repeats")
    streams = iter(
        np.random.SeedSequence(config["convergence_seed"]).spawn(len(path_counts) * n_repeats)
    )
    convergence_rows, repeat_rows = [], []
    for n_paths in path_counts:
        errors, standard_errors, runtimes = [], [], []
        for repeat in range(n_repeats):
            start = perf_counter()
            estimate = monte_carlo_price(
                model,
                initial,
                strike,
                maturity,
                n_paths,
                rng=np.random.default_rng(next(streams)),
                discount_factor=discount,
                batch_size=config["batch_size"],
            )
            seconds = perf_counter() - start
            error = estimate.price - base_exact
            errors.append(error)
            standard_errors.append(estimate.standard_error)
            runtimes.append(seconds)
            repeat_rows.append(
                {
                    "n_paths": n_paths,
                    "repeat": repeat,
                    "analytic_price": base_exact,
                    "mc_price": estimate.price,
                    "error": error,
                    "standard_error": estimate.standard_error,
                    "mc_seconds": seconds,
                }
            )
        convergence_rows.append(
            {
                "n_paths": n_paths,
                "n_repeats": n_repeats,
                "price_rmse": float(np.sqrt(np.mean(np.square(errors)))),
                "mean_error": float(np.mean(errors)),
                "mean_reported_se": float(np.mean(standard_errors)),
                "mean_mc_seconds": float(np.mean(runtimes)),
            }
        )

    packages = {}
    for package in ("numpy", "scipy", "matplotlib", "torch", "pytest", "nbclient"):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = None
    summary = {
        "result_origin": "independent milestone-1 run; not published paper results",
        "config": config,
        "resolved_correlation": correlation.tolist(),
        "annual_covariance": model.covariance.tolist(),
        "basket_normal_volatility": model.basket_volatility,
        "base_analytic_price": base_exact,
        "price_rmse_across_test_states": float(
            np.sqrt(np.mean([row["error"] ** 2 for row in state_rows]))
        ),
        "greek_rmse": None,
        "greek_status": "deferred to milestone 2; no pathwise or autograd labels yet",
        "training_sample_size": None,
        "test_state_count": len(states),
        "mc_paths_per_test_state": config["n_paths_per_state"],
        "analytic_seconds_all_test_states": analytic_seconds,
        "mc_seconds_all_test_states": sum(row["mc_seconds"] for row in state_rows),
        "empirical_ci95_coverage_fraction": float(
            np.mean(
                [row["ci95_low"] <= row["analytic_price"] <= row["ci95_high"] for row in state_rows]
            )
        ),
        "runtime_scope": "wall time; MC includes RNG, simulation, payoff and reduction; no warmup",
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "packages": packages,
        "reproducibility": "seeds and float64 fixed; runtimes and cross-platform roundoff may vary",
        "convergence": convergence_rows,
    }
    _write_csv(output / "test_state_prices.csv", state_rows)
    _write_csv(output / "convergence.csv", convergence_rows)
    _write_csv(output / "convergence_repeats.csv", repeat_rows)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    _plot(output, model, states, state_rows, convergence_rows, config)
    return summary


def _plot(output, model, states, state_rows, convergence_rows, config):
    # Plot dependency is optional for the pricing library, required for this experiment.
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)
    basket_levels = states @ model.weights
    grid = np.linspace(basket_levels.min() - 2, basket_levels.max() + 2, 250)
    # Exact scalar basket law, valid for signed or unnormalized weights too.
    analytic = bachelier_price(
        grid,
        config["strike"],
        model.basket_volatility,
        config["time_to_maturity"],
        discount_factor=config["discount_factor"],
    )
    axes[0].plot(grid, analytic, color="#222222", label="Analytical Bachelier")
    axes[0].errorbar(
        basket_levels,
        [r["mc_price"] for r in state_rows],
        yerr=[(r["ci95_high"] - r["ci95_low"]) / 2 for r in state_rows],
        fmt="o",
        ms=4,
        capsize=2,
        color="#0072B2",
        label="MC with nominal 95% CI",
    )
    axes[0].set(
        xlabel="Basket forward (asset units)",
        ylabel="Call price (asset units)",
        title=f"Independent test states ({config['n_paths_per_state']:,} paths each)",
    )
    axes[0].legend(fontsize=9)
    n = np.array([r["n_paths"] for r in convergence_rows])
    rmse = np.array([r["price_rmse"] for r in convergence_rows])
    axes[1].loglog(n, rmse, "o-", color="#0072B2", label="RMSE across independent runs")
    axes[1].loglog(
        n,
        [r["mean_reported_se"] for r in convergence_rows],
        "s--",
        color="#D55E00",
        label="Mean estimated standard error",
    )
    axes[1].loglog(
        n,
        rmse[0] * np.sqrt(n[0] / n),
        ":",
        color="#222222",
        label=r"$N^{-1/2}$ reference (anchored at first RMSE)",
    )
    axes[1].set(
        xlabel="Monte Carlo paths per run",
        ylabel="Price error (asset units)",
        title=f"One fixed state; {config['n_repeats']} repeats per path count",
    )
    axes[1].legend(fontsize=8)
    for axis in axes:
        axis.grid(alpha=0.2)
    fig.suptitle("Milestone 1 · Independent Bachelier validation · Not a Figure 3 reproduction")
    fig.savefig(output / "bachelier_validation.png", dpi=160)
    fig.savefig(output / "bachelier_validation.svg")
    plt.close(fig)
