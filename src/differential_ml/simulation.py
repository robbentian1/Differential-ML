"""Exact terminal sampling and European basket payoffs; no Euler discretization."""

import numpy as np
from numpy.typing import ArrayLike

from differential_ml.bachelier import (
    BachelierBasket,
    FloatArray,
    OptionType,
    _finite_array,
    _nonnegative_scalar,
    _option_sign,
)


def _positive_int(value: int, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a positive integer")
    if value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def simulate_terminal(
    model: BachelierBasket,
    forwards: ArrayLike,
    time_to_maturity: float,
    n_paths: int,
    *,
    rng: np.random.Generator,
) -> FloatArray:
    """Sample F_T = F_0 + sqrt(T) L Z, L L^T = annual covariance.

    A caller-owned Generator makes randomness explicit and avoids global state.
    Only one initial state is accepted; return shape is (n_paths, n_assets).
    """
    state = model.validate_forwards(forwards)
    if state.ndim != 1:
        raise ValueError("simulation requires one initial state with shape (n_assets,)")
    maturity = _nonnegative_scalar(time_to_maturity, "time_to_maturity")
    n_paths = _positive_int(n_paths, "n_paths")
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a numpy.random.Generator")
    normals = rng.standard_normal((n_paths, model.n_assets))
    return state + np.sqrt(maturity) * (normals @ model.diffusion_factor.T)


def basket_payoff(
    terminal_states: ArrayLike,
    weights: ArrayLike,
    strike: float,
    *,
    option: OptionType = "call",
) -> FloatArray:
    """Undiscounted max(sign * (w^T F_T - K), 0), one payoff per path."""
    terminal = _finite_array(terminal_states, "terminal_states")
    weights = _finite_array(weights, "weights")
    strike_array = _finite_array(strike, "strike")
    if weights.ndim != 1 or weights.size == 0:
        raise ValueError("weights must be a nonempty vector")
    if terminal.ndim < 1 or terminal.shape[-1] != weights.size:
        raise ValueError("terminal_states' last axis must match weights")
    if strike_array.ndim != 0:
        raise ValueError("strike must be a scalar")
    return np.maximum(_option_sign(option) * (terminal @ weights - strike_array), 0)
