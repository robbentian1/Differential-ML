"""Plain iid Monte Carlo with stable streaming moments and asymptotic intervals."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import ndtri

from differential_ml.bachelier import BachelierBasket, OptionType, _discount
from differential_ml.simulation import _positive_int, basket_payoff, simulate_terminal


@dataclass(frozen=True)
class MonteCarloEstimate:
    price: float
    standard_error: float
    n_paths: int

    def confidence_interval(self, level: float = 0.95) -> tuple[float, float]:
        """Asymptotic two-sided normal CI, not a finite-sample coverage guarantee.

        All-zero observed payoffs imply zero empirical SE, even when an unobserved
        rare event has positive value. Avoid interpreting this as certainty.
        """
        if not np.isfinite(level) or not 0 < level < 1:
            raise ValueError("level must be strictly between zero and one")
        half_width = float(ndtri((1 + level) / 2)) * self.standard_error
        return self.price - half_width, self.price + half_width


def monte_carlo_price(
    model: BachelierBasket,
    forwards: ArrayLike,
    strike: float,
    time_to_maturity: float,
    n_paths: int,
    *,
    rng: np.random.Generator,
    option: OptionType = "call",
    discount_factor: float = 1.0,
    batch_size: int = 65_536,
) -> MonteCarloEstimate:
    """Estimate E[D payoff] and sample-std(D payoff)/sqrt(n) in bounded memory.

    Parallel variance combination avoids cancellation in E[Y^2] - E[Y]^2.
    There is no antithetic sampling: every path is an independent observation.
    """
    n_paths = _positive_int(n_paths, "n_paths")
    batch_size = _positive_int(batch_size, "batch_size")
    if n_paths < 2:
        raise ValueError("n_paths must be at least two to estimate standard error")
    discount = _discount(discount_factor)
    count, mean, m2 = 0, 0.0, 0.0
    while count < n_paths:
        size = min(batch_size, n_paths - count)
        terminal = simulate_terminal(model, forwards, time_to_maturity, size, rng=rng)
        values = discount * basket_payoff(terminal, model.weights, strike, option=option)
        batch_mean = float(np.mean(values))
        batch_m2 = float(np.sum((values - batch_mean) ** 2))
        difference = batch_mean - mean
        combined = count + size
        m2 += batch_m2 + difference**2 * count * size / combined
        mean += difference * size / combined
        count = combined
    return MonteCarloEstimate(mean, float(np.sqrt(m2 / (count - 1) / count)), count)
