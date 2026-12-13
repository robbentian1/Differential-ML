"""Independent pricing/learning research; core exports retain the NumPy-only API."""

from differential_ml.bachelier import BachelierBasket, bachelier_price, basket_price
from differential_ml.monte_carlo import MonteCarloEstimate, monte_carlo_price
from differential_ml.simulation import basket_payoff, simulate_terminal

__all__ = [
    "BachelierBasket",
    "MonteCarloEstimate",
    "bachelier_price",
    "basket_payoff",
    "basket_price",
    "monte_carlo_price",
    "simulate_terminal",
]
