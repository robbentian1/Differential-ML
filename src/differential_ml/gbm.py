"""Risk-neutral correlated GBM with exact log increments on specified dates.

Market input columns: d absolute spots, one parallel volatility level (decimal),
and a continuously compounded rate (decimal). Asset vol_i = level * relative_i.
Dividends are fixed continuous yields. All tensors use float64 on CPU.
"""

from dataclasses import dataclass

import numpy as np
import torch
from scipy.special import ndtr


def black_scholes(spot, strike, volatility, maturity, rate=0.0, dividend=0.0, option="call"):
    """Return price, spot delta, vega per 1.0 vol, rho per 1.0 rate.

    At a deterministic exercise kink, delta is a symmetric convention, not a
    classical derivative. Gamma is deliberately not returned.
    """
    s, k, v, t, r, q = np.broadcast_arrays(
        *[np.asarray(a, dtype=float) for a in (spot, strike, volatility, maturity, rate, dividend)]
    )
    if not all(np.isfinite(a).all() for a in (s, k, v, t, r, q)):
        raise ValueError("Black-Scholes inputs must be finite")
    if np.any(s <= 0) or np.any(k <= 0) or np.any(v < 0) or np.any(t < 0):
        raise ValueError("positive spots/strikes, nonnegative vol/time required")
    if option not in ("call", "put"):
        raise ValueError("option must be call or put")
    sign = 1 if option == "call" else -1
    std = v * np.sqrt(t)
    f = s * np.exp((r - q) * t)
    m = np.log(f / k)
    d1 = np.divide(m, std, out=np.zeros_like(std), where=std > 0) + std / 2
    d2 = d1 - std
    exercise = np.where(f > k, 1.0, np.where(f < k, 0.0, 0.5))
    prob1 = np.where(std > 0, ndtr(sign * d1), exercise if sign == 1 else 1 - exercise)
    prob2 = np.where(std > 0, ndtr(sign * d2), exercise if sign == 1 else 1 - exercise)
    dq, dr = np.exp(-q * t), np.exp(-r * t)
    price = sign * (s * dq * prob1 - k * dr * prob2)
    delta = sign * dq * prob1
    vega = np.where(std > 0, s * dq * np.exp(-d1 * d1 / 2) / np.sqrt(2 * np.pi) * np.sqrt(t), 0)
    rho = sign * k * t * dr * prob2
    return {"price": price, "delta": delta, "vega": vega, "rho": rho}


@dataclass
class GBM:
    correlation: np.ndarray
    relative_vols: np.ndarray
    dividends: np.ndarray

    def __post_init__(self):
        self.correlation = np.array(self.correlation, dtype=float, copy=True)
        self.relative_vols = np.array(self.relative_vols, dtype=float, copy=True)
        self.dividends = np.array(self.dividends, dtype=float, copy=True)
        d = len(self.relative_vols)
        if d == 0 or self.relative_vols.shape != (d,) or self.dividends.shape != (d,):
            raise ValueError("volatility loadings/dividends must be matching vectors")
        if not all(
            np.isfinite(a).all() for a in (self.correlation, self.relative_vols, self.dividends)
        ):
            raise ValueError("model parameters must be finite")
        if np.any(self.relative_vols <= 0) or self.correlation.shape != (d, d):
            raise ValueError("positive relative vols and square correlation required")
        if not np.allclose(self.correlation, self.correlation.T, atol=1e-12, rtol=0):
            raise ValueError("correlation must be symmetric")
        if not np.allclose(np.diag(self.correlation), 1, atol=1e-12, rtol=0):
            raise ValueError("correlation must have unit diagonal")
        try:
            self.cholesky = np.linalg.cholesky(self.correlation)
        except np.linalg.LinAlgError as error:
            raise ValueError("GBM requires positive definite correlation for LR scores") from error
        self.inverse = np.linalg.inv(self.correlation)

    @property
    def dimension(self):
        return len(self.relative_vols)

    def validate_states(self, states):
        states = np.asarray(states, dtype=float)
        if states.ndim != 2 or states.shape[1] != self.dimension + 2:
            raise ValueError("states must have shape (n, assets+2)")
        if not np.isfinite(states).all() or np.any(states[:, : self.dimension + 1] <= 0):
            raise ValueError("finite states with positive spots and volatility required")
        return states

    def paths(self, states, times, independent_normals):
        """Return exact sampled spots and correlated standardized log shocks."""
        times = np.asarray(times, dtype=float)
        if (
            times.ndim != 1
            or len(times) == 0
            or not np.isfinite(times).all()
            or np.any(np.diff(np.r_[0, times]) <= 0)
        ):
            raise ValueError("observation dates must be strictly increasing and positive")
        if independent_normals.shape != (len(states), len(times), self.dimension):
            raise ValueError("shock tensor shape mismatch")
        dtype = states.dtype
        dt = torch.tensor(np.diff(np.r_[0, times]), dtype=dtype)
        corr = torch.tensor(self.cholesky, dtype=dtype)
        z = independent_normals @ corr.T
        sigma = states[:, self.dimension : self.dimension + 1] * torch.tensor(
            self.relative_vols, dtype=dtype
        )
        rate = states[:, -1:]
        dividend = torch.tensor(self.dividends, dtype=dtype)
        increments = (rate - dividend - sigma.square() / 2)[:, None, :] * dt[None, :, None] + sigma[
            :, None, :
        ] * dt.sqrt()[None, :, None] * z
        spots = states[:, None, : self.dimension] * torch.exp(increments.cumsum(dim=1))
        return spots, z


def geometric_basket(model, state, weights, strike, maturity, option="call"):
    """Exact geometric-basket price and Greeks w.r.t. all market columns.

    Weights must be nonnegative and sum to one. The log-basket is normal; its
    effective forward includes the geometric averaging drift adjustment.
    PyTorch differentiates this smooth closed-form reference, not simulated payoffs.
    """
    state = model.validate_states(np.atleast_2d(state))
    w = np.asarray(weights, dtype=float)
    if (
        w.shape != (model.dimension,)
        or np.any(w < 0)
        or not np.isclose(w.sum(), 1)
        or strike <= 0
        or maturity <= 0
    ):
        raise ValueError("normalized nonnegative weights, positive strike/time required")
    if option not in ("call", "put"):
        raise ValueError("invalid option")
    x = torch.tensor(state, dtype=torch.float64, requires_grad=True)
    weights_t = torch.tensor(w)
    sigma = x[:, -2, None] * torch.tensor(model.relative_vols)
    variance = torch.einsum(
        "ni,ij,nj->n", sigma * weights_t, torch.tensor(model.correlation), sigma * weights_t
    )
    logmean = (x[:, : model.dimension].log() * weights_t).sum(1) + (
        x[:, -1] - float(w @ model.dividends) - (sigma.square() * weights_t).sum(1) / 2
    ) * maturity
    std = (variance * maturity).sqrt()
    forward = torch.exp(logmean + variance * maturity / 2)
    d1 = (forward.log() - np.log(strike)) / std + std / 2
    sign = 1 if option == "call" else -1

    def cdf(t):
        return 0.5 * (1 + torch.erf(t / np.sqrt(2)))

    price = (
        torch.exp(-x[:, -1] * maturity)
        * sign
        * (forward * cdf(sign * d1) - strike * cdf(sign * (d1 - std)))
    )
    (gradient,) = torch.autograd.grad(price.sum(), x)
    return price.detach().numpy(), gradient.detach().numpy()
