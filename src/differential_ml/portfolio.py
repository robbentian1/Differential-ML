"""Shared-factor book aggregation, paired scenarios, attribution and illustrative hedges."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.optimize import lsq_linear

from differential_ml.experiments import make_cases, write_csv, write_json
from differential_ml.gbm import black_scholes
from differential_ml.labels import path_labels


@dataclass(frozen=True)
class Position:
    name: str
    case: str
    quantity: float
    multiplier: float = 1.0
    assets: tuple = (0, 1, 2)

    def __post_init__(self):
        if not np.isfinite([self.quantity, self.multiplier]).all() or self.multiplier <= 0:
            raise ValueError("finite quantities and positive multipliers required")
        if len(set(self.assets)) != len(self.assets) or min(self.assets, default=-1) < 0:
            raise ValueError("unique nonnegative asset indices required")


def map_state(state, assets):
    return np.asarray(state)[[*assets, len(state) - 2, len(state) - 1]]


def aggregate(positions, state, evaluator):
    """Evaluator returns per-unit value and local market gradient, before q*m."""
    total, gradient, attribution = 0.0, np.zeros(len(state)), []
    for position in positions:
        value, local = evaluator(position, map_state(state, position.assets))
        factor = position.quantity * position.multiplier
        mapped = np.zeros(len(state))
        mapped[list(position.assets)] = local[:-2]
        mapped[-2:] = local[-2:]
        total += factor * value
        gradient += factor * mapped
        attribution.append(
            {
                "instrument": position.name,
                "quantity": position.quantity,
                "multiplier": position.multiplier,
                "unit_value": float(value),
                "position_value": float(factor * value),
                **{f"delta_{j}": float(factor * mapped[j]) for j in range(len(state) - 2)},
                "vega_per_1pct": float(factor * mapped[-2] * 0.01),
                "rho_per_1bp": float(factor * mapped[-1] * 0.0001),
            }
        )
    return total, gradient, attribution


def hedge_comparison(gradient, state):
    """Continuous illustrative hedge sizes, bounded +/-250; no return forecast.

    Minimize squared residual first-order P&L under 10-unit independent spot
    moves and 0.05 common vol move. Rho is reported but not targeted. Include
    stocks and optionally one new ATM 1y call on asset 0; friction assumptions
    are 5bp of stock notional plus 1 cent per option unit. Premiums require cash.
    """
    state = np.asarray(state, dtype=float)
    gradient = np.asarray(gradient, dtype=float)
    d = len(state) - 2
    bs = black_scholes(state[0], 100, state[-2], 1, state[-1], 0.01)
    option_risk = np.zeros(d + 2)
    option_risk[0], option_risk[-2], option_risk[-1] = bs["delta"], bs["vega"], bs["rho"]
    stocks = np.zeros((d + 2, d))
    stocks[:d, :] = np.eye(d)
    results = []
    for label, instruments in [
        ("stocks_only", stocks),
        ("stocks_and_call", np.column_stack([stocks, option_risk])),
    ]:
        scales = np.r_[np.full(d, 10.0), 0.05]
        solution = lsq_linear(
            scales[:, None] * instruments[:-1], -scales * gradient[:-1], bounds=(-250, 250)
        )
        residual = gradient + instruments @ solution.x
        prices = np.r_[state[:d], float(bs["price"])][: len(solution.x)]
        costs = np.r_[state[:d] * 0.0005, 0.01][: len(solution.x)]
        results.append(
            {
                "hedge": label,
                "quantities": solution.x.tolist(),
                "residual_gradient": residual.tolist(),
                "scaled_risk_before": float(np.linalg.norm(scales * gradient[:-1])),
                "scaled_risk_after": float(np.linalg.norm(scales * residual[:-1])),
                "premium_cash_outlay": float(prices @ solution.x),
                "assumed_transaction_cost": float(costs @ abs(solution.x)),
                "bound": 250.0,
                "rate_risk_targeted": False,
            }
        )
    return results


def portfolio_demo(root, output, selected, n_paths=131072, seed=883721):
    """Revalue new-issue notes and options at time zero under simultaneous shocks.

    Same instrument-level paths price base/shock, so P&L uncertainty is a paired
    SE; instrument streams are independent, so position variances add. Market
    correlation within each instrument remains shared. No seasoned-note claim.
    """
    required = ["vanilla_d1", "arithmetic_d3", "geometric_d3", "worst_d3", "autocallable_d3"]
    if any((name, "differential") not in selected for name in required):
        return None
    cases = {c.name: c for c in make_cases(required, root)}
    positions = [
        Position("Vanilla call", "vanilla_d1", 10, 1, (0,)),
        Position("Arithmetic basket call", "arithmetic_d3", -7),
        Position("Geometric basket call", "geometric_d3", 4),
        Position("Worst-of put", "worst_d3", 5, 100),
        Position("Autocallable note", "autocallable_d3", -6),
    ]
    state = np.array([100, 100, 100, 0.25, 0.03], dtype=float)
    changes = {
        "base": np.zeros(5),
        "equity_down_10pct": [-10, -10, -10, 0, 0],
        "combined_stress": [-20, -15, -10, 0.08, -0.01],
        "equity_up_vol_down": [10, 8, 5, -0.03, 0.005],
        "vol_up_5pts": [0, 0, 0, 0.05, 0],
        "rates_up_100bp": [0, 0, 0, 0, 0.01],
    }
    scenarios = {name: state + np.asarray(change) for name, change in changes.items()}
    reference = {name: {} for name in scenarios}
    reference_start = perf_counter()
    for position_index, position in enumerate(positions):
        case = cases[position.case]
        rng = np.random.default_rng(seed + position_index)
        # Common paths reused across all scenarios, separate from all learning/test paths.
        noise = rng.normal(size=(n_paths, len(case.product.times), case.d))
        for name, shocked in scenarios.items():
            local = map_state(shocked, position.assets)
            y, g = path_labels(case.model, case.product, np.tile(local, (n_paths, 1)), noise)
            reference[name][position.name] = (y, g)
    reference_seconds = perf_counter() - reference_start

    def ref_evaluator(name):
        return lambda p, _: (reference[name][p.name][0].mean(), reference[name][p.name][1].mean(0))

    base_value, base_g, attributes = aggregate(positions, state, ref_evaluator("base"))
    write_csv(output / "portfolio_attribution.csv", attributes)
    scenario_rows, exposure_rows = [], []
    for name, shocked in scenarios.items():
        value, g, attribution = aggregate(positions, shocked, ref_evaluator(name))
        pnl_variance = 0.0
        value_variance = 0.0
        gradient_variance = np.zeros(len(state))
        for p in positions:
            y, samples = reference[name][p.name]
            base_y = reference["base"][p.name][0]
            pnl_variance += (p.quantity * p.multiplier) ** 2 * np.var(y - base_y, ddof=1) / n_paths
            value_variance += (p.quantity * p.multiplier) ** 2 * np.var(y, ddof=1) / n_paths
            mapped = np.zeros(len(state))
            mapped[list(p.assets)] = samples[:, :-2].var(0, ddof=1) / n_paths
            mapped[-2:] = samples[:, -2:].var(0, ddof=1) / n_paths
            gradient_variance += (p.quantity * p.multiplier) ** 2 * mapped
        for j, val in enumerate(g):
            exposure_rows.append(
                {
                    "scenario": name,
                    "factor": f"spot_{j}" if j < 3 else ("vega" if j == 3 else "rho"),
                    "reference_exposure": float(val),
                    "standard_error": float(np.sqrt(gradient_variance[j])),
                }
            )
        for method in ("standard", "differential"):

            def evaluator(p, x, method=method):
                predicted, grad = selected[(p.case, method)].predict(x[None, :])
                return predicted[0], grad[0]

            tick = perf_counter()
            sy, sg, _ = aggregate(positions, shocked, evaluator)
            by, bg, _ = aggregate(positions, state, evaluator)
            seconds = perf_counter() - tick
            scenario_rows.append(
                {
                    "scenario": name,
                    "method": method,
                    "reference_value": float(value),
                    "reference_value_se": float(np.sqrt(value_variance)),
                    "surrogate_value": float(sy),
                    "value_error": float(sy - value),
                    "reference_pnl": float(value - base_value),
                    "reference_pnl_paired_se": float(np.sqrt(pnl_variance)),
                    "surrogate_full_pnl": float(sy - by),
                    "surrogate_pnl_error": float(sy - by - (value - base_value)),
                    "local_reference_pnl": float(base_g @ (shocked - state)),
                    "local_surrogate_pnl": float(bg @ (shocked - state)),
                    "delta_vector_error_norm": float(np.linalg.norm(sg[:3] - g[:3])),
                    "vega_error_per_1pct": float((sg[-2] - g[-2]) * 0.01),
                    "rho_error_per_1bp": float((sg[-1] - g[-1]) * 0.0001),
                    "surrogate_base_plus_scenario_seconds": seconds,
                }
            )
    trade = Position("Additional worst-of put", "worst_d3", 3, 100)
    trade_source = positions[3]

    def trade_eval(_, local):
        return ref_evaluator("base")(trade_source, local)

    trade_value, trade_g, _ = aggregate([trade], state, trade_eval)
    report = {
        "base_state": state.tolist(),
        "base_reference_value": float(base_value),
        "base_reference_gradient": base_g.tolist(),
        "reference_seconds_all_scenarios": reference_seconds,
        "n_paths_per_instrument_scenario": n_paths,
        "seed": seed,
        "proposed_trade": {
            "quantity": 3,
            "multiplier": 100,
            "instrument": "worst-of put",
            "value_change": float(trade_value),
            "gradient_change": trade_g.tolist(),
            "new_book_value": float(base_value + trade_value),
        },
        "hedges": hedge_comparison(base_g, state),
        "limitations": (
            "New issues at valuation time only; scenarios are not return forecasts. "
            "LR autocall Greeks have reported sampling noise. Hedge uses reference "
            "first-order risk, continuous sizes, bounded positions and illustrative "
            "costs; no dynamic/realized performance claim."
        ),
    }
    write_csv(output / "portfolio_scenarios.csv", scenario_rows)
    write_csv(output / "portfolio_exposures.csv", exposure_rows)
    write_json(output / "portfolio.json", report)
    return report
