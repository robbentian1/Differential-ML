import numpy as np
import torch

from differential_ml.learning import MLP, QuadraticRegression, Surrogate, fit


def test_derivative_loss_updates_parameters_and_chain_rule():
    torch.manual_seed(3)
    network = MLP(2, width=6, depth=2).double()
    z = torch.tensor([[0.1, -0.2], [0.3, 0.4]], dtype=torch.float64, requires_grad=True)
    y = network(z)
    (g,) = torch.autograd.grad(y.sum(), z, create_graph=True)
    loss = (g - 1).square().mean()
    loss.backward()
    # A sensitivity loss must backpropagate through input gradients into weights.
    assert network.layers[0].weight.grad.abs().sum() > 0
    surrogate = Surrogate(network, np.array([10, 20]), np.array([2, 5]), 100, 7, [], 0, 0)
    x = np.array([[10.2, 19.0]])
    _, gradient = surrogate.predict(x)
    for j in range(2):
        xp, xm = x.copy(), x.copy()
        xp[:, j] += 1e-4
        xm[:, j] -= 1e-4
        yp, _ = surrogate.predict(xp)
        ym, _ = surrogate.predict(xm)
        np.testing.assert_allclose(gradient[:, j], (yp - ym) / 2e-4, rtol=1e-6)


def test_quadratic_baseline_recovers_function_and_derivatives():
    x = np.random.default_rng(3).normal(size=(200, 2))
    y = 1 + 2 * x[:, 0] + 3 * x[:, 0] * x[:, 1] + x[:, 1] ** 2
    regression = QuadraticRegression(x, y, ridge=0)
    predicted, gradient = regression.predict(x)
    np.testing.assert_allclose(predicted, y, atol=1e-12)
    np.testing.assert_allclose(
        gradient, np.column_stack([2 + 3 * x[:, 1], 3 * x[:, 0] + 2 * x[:, 1]]), atol=1e-12
    )


def test_training_replays_deterministically():
    x = np.random.default_rng(4).normal(size=(64, 1))
    y = x[:, 0] ** 2
    kwargs = dict(differential=True, epochs=4, width=6, depth=1, seed=7)
    a = fit(x, y, 2 * x, (x, y), **kwargs)
    b = fit(x, y, 2 * x, (x, y), **kwargs)
    np.testing.assert_array_equal(a.predict(x)[0], b.predict(x)[0])
    assert a.best_epoch == b.best_epoch
