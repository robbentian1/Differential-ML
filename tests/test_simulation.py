import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from differential_ml import BachelierBasket, basket_payoff, basket_price, simulate_terminal
from differential_ml.monte_carlo import monte_carlo_price


@pytest.fixture
def model():
    return BachelierBasket([0.4, 0.6], [15, 25], [[1, -0.2], [-0.2, 1]])


def test_seed_reproducibility_and_global_rng_untouched(model):
    np.random.seed(17)
    global_state = np.random.get_state()
    first = simulate_terminal(model, [100, 100], 1, 100, rng=np.random.default_rng(42))
    second = simulate_terminal(model, [100, 100], 1, 100, rng=np.random.default_rng(42))
    assert_array_equal(first, second)
    assert_array_equal(np.random.get_state()[1], global_state[1])
    different = simulate_terminal(model, [100, 100], 1, 100, rng=np.random.default_rng(43))
    assert not np.array_equal(first, different)


def test_simulated_mean_and_covariance(model):
    n, maturity = 200_000, 1.7
    initial = np.array([100, -10])
    paths = simulate_terminal(model, initial, maturity, n, rng=np.random.default_rng(987))
    target = maturity * model.covariance
    # Known Gaussian sampling variance; broad fixed tolerance avoids CI-as-certainty claims.
    assert np.all(np.abs(paths.mean(axis=0) - initial) < 6 * np.sqrt(np.diag(target) / n))
    covariance_se = np.sqrt((target**2 + np.outer(np.diag(target), np.diag(target))) / (n - 1))
    assert np.all(np.abs(np.cov(paths, rowvar=False) - target) < 6 * covariance_se)


@pytest.mark.parametrize("option", ["call", "put"])
def test_mc_price_matches_analytic_within_sampling_uncertainty(model, option):
    estimate = monte_carlo_price(
        model,
        [100, 105],
        110,
        1,
        200_000,
        rng=np.random.default_rng(1234),
        option=option,
        discount_factor=0.96,
    )
    exact = basket_price(model, [100, 105], 110, 1, option=option, discount_factor=0.96)
    assert abs(estimate.price - exact) < 6 * estimate.standard_error


def test_streamed_mc_matches_direct_sample_moments(model):
    n, seed, discount = 1003, 345, 0.93
    paths = simulate_terminal(model, [100, 100], 1, n, rng=np.random.default_rng(seed))
    values = discount * basket_payoff(paths, model.weights, 105)
    estimate = monte_carlo_price(
        model,
        [100, 100],
        105,
        1,
        n,
        rng=np.random.default_rng(seed),
        discount_factor=discount,
        batch_size=77,
    )
    assert_allclose(estimate.price, values.mean(), atol=1e-13)
    assert_allclose(estimate.standard_error, values.std(ddof=1) / np.sqrt(n), atol=1e-13)
    assert estimate.n_paths == n
    low, high = estimate.confidence_interval()
    assert_allclose(high - low, 2 * 1.959963984540054 * estimate.standard_error)


def test_expiry_and_zero_volatility_are_deterministic(model):
    estimate = monte_carlo_price(model, [120, 120], 110, 0, 17, rng=np.random.default_rng(12))
    assert_allclose(estimate.price, 10)
    assert estimate.standard_error == 0
    zero_vol = BachelierBasket([1], [0], [[1]])
    assert_array_equal(
        simulate_terminal(zero_vol, [-5], 1, 5, rng=np.random.default_rng(1)), np.full((5, 1), -5)
    )


def test_payoff_call_put_and_negative_weights():
    terminal = [[100, 90], [90, 100]]
    assert_array_equal(basket_payoff(terminal, [1, -1], 5), [5, 0])
    assert_array_equal(basket_payoff(terminal, [1, -1], 5, option="put"), [0, 15])


@pytest.mark.parametrize("n_paths", [0, -2, 1.5, True])
def test_invalid_path_counts(model, n_paths):
    with pytest.raises(ValueError):
        simulate_terminal(model, [100, 100], 1, n_paths, rng=np.random.default_rng(1))


@pytest.mark.parametrize(
    "forwards,maturity", [([100], 1), ([[100, 100]], 1), ([100, np.inf], 1), ([100, 100], -1)]
)
def test_invalid_simulation_inputs(model, forwards, maturity):
    with pytest.raises(ValueError):
        simulate_terminal(model, forwards, maturity, 10, rng=np.random.default_rng(1))


def test_invalid_mc_and_interval_inputs(model):
    with pytest.raises(ValueError):
        monte_carlo_price(model, [100, 100], 110, 1, 1, rng=np.random.default_rng(1))
    with pytest.raises(ValueError):
        monte_carlo_price(model, [100, 100], 110, 1, 10, rng=np.random.default_rng(1), batch_size=0)
    estimate = monte_carlo_price(model, [100, 100], 110, 1, 10, rng=np.random.default_rng(1))
    for level in (0, 1, -1, np.nan):
        with pytest.raises(ValueError):
            estimate.confidence_interval(level)


def test_singular_correlation_preserves_identical_increments():
    singular = BachelierBasket([0.5, 0.5], [10, 10], [[1, 1], [1, 1]])
    paths = simulate_terminal(singular, [100, 110], 1, 100, rng=np.random.default_rng(11))
    assert_allclose(paths[:, 1] - paths[:, 0], 10, atol=3e-14)
