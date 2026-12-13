"""Deterministic identities and an independent numerical integration oracle."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.integrate import quad

from differential_ml import BachelierBasket, bachelier_price, basket_price


def test_at_the_money_known_value():
    # E[Z+] = 1/sqrt(2 pi), not another call to our pricing code.
    assert_allclose(bachelier_price(100, 100, 20, 1), 20 / np.sqrt(2 * np.pi), rtol=1e-14)


@pytest.mark.parametrize("forward", [-40, 80, 100, 130])
def test_put_call_parity(forward):
    call = bachelier_price(forward, 100, 20, 2, discount_factor=0.97)
    put = bachelier_price(forward, 100, 20, 2, option="put", discount_factor=0.97)
    assert_allclose(call - put, 0.97 * (forward - 100), atol=2e-14)


@pytest.mark.parametrize(
    "forward,strike,vol,maturity",
    [
        (100, 110, 20, 1),
        (-5, -3, 8, 0.25),
        (100, 80, 25, 2),
        (100, 140, 10, 1),
    ],
)
def test_price_against_gaussian_quadrature(forward, strike, vol, maturity):
    std = vol * np.sqrt(maturity)
    threshold = (strike - forward) / std
    value, _ = quad(
        lambda z: (forward + std * z - strike) * np.exp(-z * z / 2) / np.sqrt(2 * np.pi),
        threshold,
        np.inf,
        epsabs=1e-11,
    )
    assert_allclose(bachelier_price(forward, strike, vol, maturity), value, atol=1e-10)


@pytest.mark.parametrize("vol,maturity", [(0, 1), (20, 0), (0, 0)])
@pytest.mark.parametrize("option", ["call", "put"])
def test_deterministic_limits(vol, maturity, option):
    forwards = np.array([90, 100, 110])
    sign = 1 if option == "call" else -1
    assert_allclose(
        bachelier_price(forwards, 100, vol, maturity, option=option),
        np.maximum(sign * (forwards - 100), 0),
    )


def test_basket_covariance_and_projection():
    weights, vols, corr = [0.4, 0.6], [10, 20], [[1, 0.3], [0.3, 1]]
    model = BachelierBasket(weights, vols, corr)
    covariance = np.diag(vols) @ corr @ np.diag(vols)
    expected_var = np.asarray(weights) @ covariance @ weights
    assert_allclose(model.covariance, covariance, atol=1e-12)
    assert_allclose(model.basket_volatility**2, expected_var, atol=1e-12)
    states = [[100, 100], [110, 90]]
    assert_allclose(
        basket_price(model, states, 100, 1),
        bachelier_price(np.array(states) @ weights, 100, np.sqrt(expected_var), 1),
    )


def test_singular_covariance_zero_basket_variance():
    model = BachelierBasket([1, -1], [10, 10], [[1, 1], [1, 1]])
    assert model.basket_volatility == 0
    assert_allclose(basket_price(model, [105, 100], 3, 1), 2)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"normal_volatility": -1},
        {"time_to_maturity": -1},
        {"forward": np.nan},
        {"strike": np.inf},
        {"discount_factor": 0},
        {"discount_factor": -1},
        {"option": "digital"},
    ],
)
def test_invalid_price_inputs(kwargs):
    parameters = dict(forward=100, strike=110, normal_volatility=20, time_to_maturity=1)
    parameters.update(kwargs)
    with pytest.raises(ValueError):
        bachelier_price(**parameters)


@pytest.mark.parametrize(
    "weights,vols,corr",
    [
        ([], [], []),
        ([1], [-1], [[1]]),
        ([1], [20, 20], [[1]]),
        ([0.5, 0.5], [10, 20], [[1, 0.4], [0.3, 1]]),
        ([0.5, 0.5], [10, 20], [[1, 1.1], [1.1, 1]]),
        ([1], [20], [[0.9]]),
        ([1], [np.nan], [[1]]),
    ],
)
def test_invalid_model_inputs(weights, vols, corr):
    with pytest.raises(ValueError):
        BachelierBasket(weights, vols, corr)


def test_broadcasting_monotonicity_and_bounds():
    forward = np.linspace(-50, 200, 101)[:, None]
    prices = bachelier_price(forward, [90, 100], 20, 1)
    assert prices.shape == (101, 2)
    assert np.all(np.diff(prices, axis=0) >= 0)
    assert np.all(prices[:, 0] >= prices[:, 1])
    assert np.all(prices >= np.maximum(forward - [90, 100], 0) - 1e-13)
