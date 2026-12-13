"""Pathwise/automatic and likelihood-ratio labels with explicit simulation noise."""

from dataclasses import dataclass

import numpy as np
import torch

from differential_ml.products import Autocallable


@dataclass
class Estimate:
    price: float
    price_se: float
    gradient: np.ndarray
    gradient_se: np.ndarray
    n_paths: int
    method: str


def path_labels(model, product, states, normals, method="auto"):
    """One discounted payoff and gradient estimate per state/shock path.

    Smooth European payoffs are a.s. differentiable with integrable pathwise
    derivatives. Autocallables use density scores, not AD of indicators. LR
    labels are unbiased in this full-rank, positive-volatility GBM, but can be
    very noisy. A deterministic final-notional control variate reduces variance.
    """
    states = model.validate_states(states)
    method = (
        ("lr" if isinstance(product, Autocallable) else "pathwise") if method == "auto" else method
    )
    if method not in ("lr", "pathwise", "price"):
        raise ValueError("method must be auto, lr, pathwise or price")
    if isinstance(product, Autocallable) and method == "pathwise":
        raise ValueError("naive pathwise Greeks are invalid for discontinuous autocallables")
    x = torch.tensor(states, dtype=torch.float64, requires_grad=method == "pathwise")
    noise = torch.as_tensor(normals, dtype=torch.float64)
    paths, z = model.paths(x, product.times, noise)
    flows = product.cashflows(paths)
    times = torch.tensor(product.times, dtype=x.dtype)
    discounted = flows * torch.exp(-x[:, -1, None] * times)
    price = discounted.sum(1)
    if method == "pathwise":
        (gradient,) = torch.autograd.grad(price.sum(), x)
    elif method == "price":
        gradient = torch.zeros_like(x)
    else:
        dt = torch.tensor(np.diff(np.r_[0, product.times]), dtype=x.dtype)
        sigma = x[:, -2, None] * torch.tensor(model.relative_vols)
        a = z @ torch.tensor(model.inverse)
        spot_score = a[:, 0, :] / (x[:, : model.dimension] * sigma * dt[0].sqrt())
        vol_score = ((z * a).sum(2) - model.dimension) / x[:, -2, None]
        vol_score -= dt.sqrt() * (a * torch.tensor(model.relative_vols)).sum(2)
        rate_score = dt.sqrt() * (a / sigma[:, None, :]).sum(2)
        baseline = torch.zeros_like(flows)
        if isinstance(product, Autocallable):
            baseline[:, -1] = product.notional
        centered = (flows - baseline) * torch.exp(-x[:, -1, None] * times)
        delta = centered.sum(1)[:, None] * spot_score
        vega = (centered * vol_score.cumsum(1)).sum(1)
        rho = (centered * rate_score.cumsum(1) - times * discounted).sum(1)
        gradient = torch.cat([delta, vega[:, None], rho[:, None]], dim=1)
    return price.detach().numpy(), gradient.detach().numpy()


def dataset(model, product, states, n_inner, seed, method="auto", chunk_paths=16384):
    """Average n_inner iid payoff/gradient labels per state, in bounded memory.

    Targets remain noisy MC estimates; they are never claimed to be exact prices.
    Seeds belong to callers and must differ across split roles.
    """
    states = model.validate_states(states)
    if not isinstance(n_inner, int) or n_inner < 1:
        raise ValueError("n_inner must be a positive integer")
    rng = np.random.default_rng(seed)
    values, gradients = [], []
    batch_states = max(1, chunk_paths // n_inner)
    for start in range(0, len(states), batch_states):
        block = states[start : start + batch_states]
        noise = rng.standard_normal((len(block) * n_inner, len(product.times), model.dimension))
        y, g = path_labels(model, product, np.repeat(block, n_inner, axis=0), noise, method)
        values.append(y.reshape(len(block), n_inner).mean(1))
        gradients.append(g.reshape(len(block), n_inner, -1).mean(1))
    return np.concatenate(values), np.concatenate(gradients)


def estimate(model, product, state, n_paths, seed, method="auto", batch_size=16384):
    """Independent-path means and standard errors, including Greek uncertainty."""
    if n_paths < 2:
        raise ValueError("at least two paths required")
    state = model.validate_states(np.atleast_2d(state))
    if len(state) != 1:
        raise ValueError("estimate prices one state at a time")
    rng = np.random.default_rng(seed)
    total = np.zeros(state.shape[1] + 1)
    m2 = total.copy()
    count = 0
    while count < n_paths:
        n = min(batch_size, n_paths - count)
        noise = rng.standard_normal((n, len(product.times), model.dimension))
        y, g = path_labels(model, product, np.repeat(state, n, axis=0), noise, method)
        samples = np.column_stack([y, g])
        mean = samples.mean(0)
        delta = mean - total
        m2 += ((samples - mean) ** 2).sum(0) + delta**2 * count * n / (count + n)
        total += delta * n / (count + n)
        count += n
    se = np.sqrt(m2 / (count - 1) / count)
    resolved = (
        ("lr" if isinstance(product, Autocallable) else "pathwise") if method == "auto" else method
    )
    return Estimate(float(total[0]), float(se[0]), total[1:], se[1:], n_paths, resolved)


def finite_difference_paths(model, product, state, normals, bumps):
    """Central CRN difference per path; finite-bump bias is assessed separately."""
    state = np.asarray(state, dtype=float)
    columns = []
    for j, bump in enumerate(bumps):
        if bump <= 0:
            raise ValueError("positive finite-difference bumps required")
        plus, minus = state.copy(), state.copy()
        plus[j] += bump
        minus[j] -= bump
        yp, _ = path_labels(model, product, np.tile(plus, (len(normals), 1)), normals, "price")
        ym, _ = path_labels(model, product, np.tile(minus, (len(normals), 1)), normals, "price")
        columns.append((yp - ym) / (2 * bump))
    return np.column_stack(columns)
