"""Gaussian basket model and exact European prices, using absolute normal volatility.

The inputs are forwards (or driftless asset levels at zero rates). Discounting is
explicit and never changes their drift. No lognormal/Black-Scholes assumptions apply.
"""

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import ndtr

FloatArray = NDArray[np.float64]
OptionType = Literal["call", "put"]


def _finite_array(value: ArrayLike, name: str) -> FloatArray:
    array = np.asarray(value, dtype=np.float64)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite")
    return array


def _nonnegative_scalar(value: float, name: str) -> float:
    array = _finite_array(value, name)
    if array.ndim != 0 or array < 0:
        raise ValueError(f"{name} must be a nonnegative scalar")
    return float(array)


def _discount(value: float) -> float:
    result = _nonnegative_scalar(value, "discount_factor")
    if result == 0:
        raise ValueError("discount_factor must be positive")
    return result


def _option_sign(option: OptionType) -> float:
    if option not in ("call", "put"):
        raise ValueError("option must be 'call' or 'put'")
    return 1.0 if option == "call" else -1.0


@dataclass(frozen=True, eq=False)
class BachelierBasket:
    """Constant normal volatilities, correlations and fixed basket weights.

    ``volatilities[j]`` is asset units / sqrt(year); weights need not sum to one.
    Singular positive semidefinite correlations are supported via an eigen-root.
    Arrays are copied and marked read-only to avoid accidental parameter changes.
    """

    weights: ArrayLike
    volatilities: ArrayLike
    correlation: ArrayLike
    covariance: FloatArray = field(init=False, repr=False)
    diffusion_factor: FloatArray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        weights = _finite_array(self.weights, "weights").copy()
        vols = _finite_array(self.volatilities, "volatilities").copy()
        corr = _finite_array(self.correlation, "correlation").copy()
        if weights.ndim != 1 or weights.size == 0:
            raise ValueError("weights must be a nonempty vector")
        if vols.shape != weights.shape or np.any(vols < 0):
            raise ValueError("volatilities must be nonnegative and match weights")
        if corr.shape != (weights.size, weights.size):
            raise ValueError("correlation must be square with one row per asset")
        if not np.allclose(corr, corr.T, rtol=0, atol=1e-12):
            raise ValueError("correlation must be symmetric")
        if not np.allclose(np.diag(corr), 1.0, rtol=0, atol=1e-12):
            raise ValueError("correlation must have unit diagonal")
        corr = (corr + corr.T) / 2
        eigenvalues, eigenvectors = np.linalg.eigh(corr)
        tolerance = 1e-12 * max(1.0, float(np.max(np.abs(eigenvalues))))
        if np.min(eigenvalues) < -tolerance:
            raise ValueError("correlation must be positive semidefinite")
        # Only roundoff-scale negative eigenvalues are clipped, never invalid matrices.
        factor = vols[:, None] * (eigenvectors * np.sqrt(np.maximum(eigenvalues, 0)))
        covariance = factor @ factor.T
        for name, value in (
            ("weights", weights),
            ("volatilities", vols),
            ("correlation", corr),
            ("covariance", covariance),
            ("diffusion_factor", factor),
        ):
            value.setflags(write=False)
            object.__setattr__(self, name, value)

    @property
    def n_assets(self) -> int:
        return self.weights.size

    @property
    def basket_volatility(self) -> float:
        """Annual normal volatility sqrt(w^T covariance w), evaluated as a norm."""
        return float(np.linalg.norm(self.diffusion_factor.T @ self.weights))

    def validate_forwards(self, forwards: ArrayLike) -> FloatArray:
        """Accept one state (d,) or batches (..., d), including negative levels."""
        result = _finite_array(forwards, "forwards")
        if result.ndim == 0 or result.shape[-1] != self.n_assets:
            raise ValueError("forwards' last axis must match the number of assets")
        return result


def bachelier_price(
    forward: ArrayLike,
    strike: ArrayLike,
    normal_volatility: ArrayLike,
    time_to_maturity: float,
    *,
    option: OptionType = "call",
    discount_factor: float = 1.0,
) -> FloatArray:
    """Exact discounted call/put value; broadcast forward, strike and normal vol.

    For a call, D[(F-K) Phi(d) + s phi(d)], s = sigma sqrt(T), d=(F-K)/s.
    At s=0 the result is discounted intrinsic value, without division by zero.
    """
    forward = _finite_array(forward, "forward")
    strike = _finite_array(strike, "strike")
    volatility = _finite_array(normal_volatility, "normal_volatility")
    if np.any(volatility < 0):
        raise ValueError("normal_volatility must be nonnegative")
    maturity = _nonnegative_scalar(time_to_maturity, "time_to_maturity")
    discount = _discount(discount_factor)
    sign = _option_sign(option)
    signed_moneyness, std = np.broadcast_arrays(
        sign * (forward - strike), volatility * np.sqrt(maturity)
    )
    d = np.divide(signed_moneyness, std, out=np.zeros_like(std), where=std > 0)
    gaussian_value = signed_moneyness * ndtr(d) + std * np.exp(-0.5 * d**2) / np.sqrt(2 * np.pi)
    return discount * np.maximum(
        np.where(std > 0, gaussian_value, np.maximum(signed_moneyness, 0)), 0
    )


def basket_price(
    model: BachelierBasket,
    forwards: ArrayLike,
    strike: float,
    time_to_maturity: float,
    *,
    option: OptionType = "call",
    discount_factor: float = 1.0,
) -> FloatArray:
    """Reduce a correlated d-asset basket to its exact one-dimensional Gaussian law."""
    states = model.validate_forwards(forwards)
    return bachelier_price(
        states @ model.weights,
        strike,
        model.basket_volatility,
        time_to_maturity,
        option=option,
        discount_factor=discount_factor,
    )
