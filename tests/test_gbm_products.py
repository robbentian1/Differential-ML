from dataclasses import replace

import numpy as np
import pytest
import torch
from numpy.testing import assert_allclose

from differential_ml.gbm import GBM, black_scholes, geometric_basket
from differential_ml.labels import estimate, finite_difference_paths, path_labels
from differential_ml.products import Autocallable, European


def model(d=1):
    return GBM(0.65 * np.eye(d) + 0.35 * np.ones((d, d)), np.ones(d), np.full(d, 0.01))


def test_black_scholes_known_prices_and_units():
    result = black_scholes(100, 100, 0.2, 1, 0.05)
    assert_allclose(result["price"], 10.450583572185565, atol=1e-12)
    assert_allclose(result["delta"], 0.6368306511756191, atol=1e-12)
    assert_allclose(result["vega"], 37.52403469169379, atol=1e-12)
    for option in ("call", "put"):
        base = black_scholes(90, 100, 0.25, 1.3, 0.03, 0.02, option)
        for name, index, bump in [("delta", 0, 0.001), ("vega", 2, 1e-5), ("rho", 4, 1e-5)]:
            plus, minus = (
                [90, 100, 0.25, 1.3, 0.03, 0.02, option],
                [90, 100, 0.25, 1.3, 0.03, 0.02, option],
            )
            plus[index] += bump
            minus[index] -= bump
            fd = (black_scholes(*plus)["price"] - black_scholes(*minus)["price"]) / (2 * bump)
            assert_allclose(base[name], fd, rtol=1e-7)


@pytest.mark.parametrize("vol,t", [(0, 1), (0.2, 0)])
def test_bs_deterministic_parity(vol, t):
    c = black_scholes(100, 95, vol, t, 0.03, 0.01)
    p = black_scholes(100, 95, vol, t, 0.03, 0.01, "put")
    assert_allclose(c["price"] - p["price"], 100 * np.exp(-0.01 * t) - 95 * np.exp(-0.03 * t))


@pytest.mark.parametrize("option", ["call", "put"])
@pytest.mark.parametrize("method", ["pathwise", "lr"])
def test_simulation_and_first_greeks_against_analytical(option, method):
    result = estimate(model(), European(option=option), [103, 0.23, 0.04], 100_000, 101, method)
    exact = black_scholes(103, 100, 0.23, 1, 0.04, 0.01, option)
    expected = np.array([exact[k] for k in ("delta", "vega", "rho")])
    assert abs(result.price - exact["price"]) < 6 * result.price_se
    assert np.all(np.abs(result.gradient - expected) < 6 * result.gradient_se)


def test_geometric_basket_against_mc_and_single_asset_bs():
    m = model(3)
    state = [100, 95, 105, 0.2, 0.03]
    product = European(kind="geometric", weights=(0.2, 0.3, 0.5))
    y, g = geometric_basket(m, state, product.weights, 100, 1)
    mc = estimate(m, product, state, 100_000, 788)
    assert abs(mc.price - y[0]) < 6 * mc.price_se
    assert np.all(np.abs(mc.gradient - g[0]) < 6 * mc.gradient_se)
    y1, g1 = geometric_basket(model(), [100, 0.2, 0.03], [1], 100, 1)
    bs = black_scholes(100, 100, 0.2, 1, 0.03, 0.01)
    assert_allclose(y1[0], bs["price"], atol=1e-12)
    assert_allclose(g1[0], [bs[k] for k in ("delta", "vega", "rho")], atol=1e-12)


def test_exact_log_increment_moments_and_correlation():
    m = model(3)
    state = np.array([100, 100, 100, 0.25, 0.03])
    n = 100_000
    x = torch.tensor(np.tile(state, (n, 1)))
    noise = torch.tensor(np.random.default_rng(19).normal(size=(n, 1, 3)))
    paths, _ = m.paths(x, [1], noise)
    logs = (paths[:, 0, :] / 100).log().numpy()
    assert_allclose(logs.mean(0), 0.03 - 0.01 - 0.25**2 / 2, atol=0.003)
    assert_allclose(np.cov(logs.T), 0.25**2 * m.correlation, atol=0.001)
    assert (paths > 0).all()


@pytest.mark.parametrize(
    "correlation", [[[1, 2], [2, 1]], [[1, 0.2], [0.3, 1]], [[0.9, 0], [0, 1]], [[1, 1], [1, 1]]]
)
def test_invalid_gbm_correlations(correlation):
    with pytest.raises(ValueError):
        GBM(correlation, [1, 1], [0, 0])


def test_autocall_payoff_examples_and_memory():
    contract = Autocallable(references=(100,))

    def flows(performances, product=contract):
        return product.cashflows(
            torch.tensor(performances, dtype=torch.float64)[None, :, None] * 100
        ).numpy()[0]

    assert_allclose(flows([1.05, 0.5, 0.5, 0.5]), [102, 0, 0, 0])
    assert_allclose(flows([0.65, 0.9, 0.9, 0.9]), [0, 2, 2, 102])
    assert_allclose(flows([0.65, 0.9, 0.9, 0.9], replace(contract, memory=True)), [0, 4, 2, 102])
    assert_allclose(flows([0.5, 0.5, 0.5, 0.5]), [0, 0, 0, 50])
    assert_allclose(flows([0.5, 0.8, 0.8, 0.9]), [0, 2, 2, 102])
    assert_allclose(
        flows([0.5, 0.8, 0.8, 0.9], replace(contract, knock_in="discrete")), [0, 2, 2, 92]
    )
    assert_allclose(flows([0.6, 0.6, 0.6, 0.6]), [0, 0, 0, 100])
    assert_allclose(flows([1, 0.5, 0.5, 0.5]), [102, 0, 0, 0])
    assert_allclose(flows([0.68] * 4, replace(contract, autocall_barrier=0.65)), [100, 0, 0, 0])


def test_autocall_lr_discounting_deterministic_principal():
    contract = Autocallable(
        references=(100,), coupon_rate=0, autocall_barrier=100, knock_in_barrier=1e-12
    )
    e = estimate(model(), contract, [100, 0.2, 0.04], 3000, 14)
    assert_allclose(e.price, 100 * np.exp(-0.04))
    assert_allclose(e.gradient, [0, 0, -100 * np.exp(-0.04)], atol=1e-12)
    assert_allclose(e.gradient_se, 0, atol=1e-12)
    with pytest.raises(ValueError):
        estimate(model(), contract, [100, 0.2, 0.04], 100, 14, "pathwise")


def test_autocall_lr_agrees_with_paired_crn_reference():
    m = model(3)
    product = Autocallable()
    state = np.array([94, 98, 102, 0.25, 0.03])
    noise = np.random.default_rng(152).normal(size=(65_536, 4, 3))
    _, lr = path_labels(m, product, np.tile(state, (len(noise), 1)), noise)
    fd = finite_difference_paths(m, product, state, noise, [0.5, 0.5, 0.5, 0.002, 0.0005])
    difference = lr - fd
    paired_se = difference.std(0, ddof=1) / np.sqrt(len(noise))
    assert np.all(np.abs(difference.mean(0)) < 6 * paired_se + 0.02)


@pytest.mark.parametrize("kind", ["vanilla", "arithmetic", "geometric", "worst"])
def test_pathwise_autograd_matches_fixed_noise_fd(kind):
    m = model(3)
    product = European(
        kind=kind, strike=1 if kind == "worst" else 100, weights=(1 / 3,) * 3, references=(100,) * 3
    )
    state = np.array([102, 97, 111, 0.25, 0.03])
    noise = np.random.default_rng(3).normal(size=(12, 1, 3))
    _, pw = path_labels(m, product, np.tile(state, (len(noise), 1)), noise)
    fd = finite_difference_paths(m, product, state, noise, [1e-4] * 3 + [1e-6, 1e-6])
    assert_allclose(pw, fd, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("reference", [np.nan, np.inf, 0.0])
def test_worst_of_requires_finite_positive_references(reference):
    with pytest.raises(ValueError):
        European(kind="worst", references=(reference,))


@pytest.mark.parametrize("kind", ["arithmetic", "geometric", "worst"])
def test_product_dimensions_cannot_silently_broadcast(kind):
    product = European(kind=kind, weights=(0.5, 0.5), references=(100, 100))
    with pytest.raises(ValueError):
        product.cashflows(torch.ones((3, 1, 1), dtype=torch.float64) * 100)


def test_asset_index_is_explicit_and_in_range():
    with pytest.raises(ValueError):
        European(asset=-1)
    with pytest.raises(ValueError):
        European(asset=1).cashflows(torch.ones((3, 1, 1), dtype=torch.float64) * 100)
