import numpy as np

from differential_ml.reduction import DifferentialPCA, DifferentialQuadratic


def test_differential_pca_recovers_basket_direction_and_preserves_constant_risk():
    rng = np.random.default_rng(11)
    x = rng.normal(size=(1000, 4)) @ np.diag([1, 2, 3, 4])
    weights = np.array([0.1, 0.2, 0.3, 0.4])
    gradient = (x @ weights > 0)[:, None] * weights
    reduction = DifferentialPCA(x, gradient)
    assert reduction.projection.shape[1] == 1
    direction = reduction.projection[:, 0]
    assert abs(np.corrcoef(x @ weights, reduction.transform(x)[:, 0])[0, 1]) > 1 - 1e-12
    assert (
        abs(direction @ weights) / (np.linalg.norm(direction) * np.linalg.norm(weights)) > 1 - 1e-12
    )
    linear = DifferentialPCA(x, np.tile(weights, (len(x), 1)))
    assert linear.projection.shape[1] == 1


def test_differential_regression_matches_quadratic_function_and_greeks():
    x = np.random.default_rng(41).normal(size=(400, 2))
    y = x[:, 0] ** 2 + 3 * x[:, 1]
    g = np.column_stack([2 * x[:, 0], np.full(len(x), 3)])
    regression = DifferentialQuadratic(x, y, g, ridge=0)
    py, pg = regression.predict(x)
    np.testing.assert_allclose(py, y, atol=1e-12)
    np.testing.assert_allclose(pg, g, atol=1e-12)
