"""Optional differential PCA and differential quadratic least squares."""

import numpy as np

from differential_ml.learning import QuadraticRegression


class DifferentialPCA:
    """Whiten inputs, then diagonalize the uncentered second moment of gradients.

    With z=(x-mu)W, chain rule gives g_z=g_x W^{-T}; constants in
    gradients are NOT removed, because linear price risk remains relevant.
    """

    def __init__(self, x, gradient, relevance_threshold=1e-6):
        self.mean = x.mean(0)
        values, vectors = np.linalg.eigh(np.cov(x, rowvar=False, ddof=0))
        keep = values > max(values.max() * 1e-12, 1e-14)
        self.whitener = vectors[:, keep] / np.sqrt(values[keep])
        transformed_gradient = gradient @ (vectors[:, keep] * np.sqrt(values[keep]))
        relevance, rotation = np.linalg.eigh(transformed_gradient.T @ transformed_gradient / len(x))
        order = np.argsort(relevance)[::-1]
        self.relevance = np.maximum(relevance[order], 0)
        rotation = rotation[:, order]
        keep_risk = self.relevance > relevance_threshold * max(self.relevance[0], 1e-14)
        self.projection = self.whitener @ rotation[:, keep_risk]

    def transform(self, x):
        return (x - self.mean) @ self.projection


class DifferentialQuadratic(QuadraticRegression):
    """Joint value/gradient least squares with the same chain rule as the MLP."""

    def __init__(self, x, y, gradient, weight=1.0, ridge=1e-5):
        self.mean, self.scale = x.mean(0), np.maximum(x.std(0), 1e-8)
        z = (x - self.mean) / self.scale
        self.pairs = [(i, j) for i in range(z.shape[1]) for j in range(i, z.shape[1])]
        features, derivatives = self.features(z)
        y_mean, y_scale = float(y.mean()), max(float(y.std()), 1e-8)
        target = gradient * self.scale / y_scale
        scale = np.maximum(np.sqrt(np.mean(target**2, axis=0)), 0.05)
        n, d = x.shape
        a_value, b_value = features / np.sqrt(n), (y - y_mean) / y_scale / np.sqrt(n)
        a_grad = (derivatives / scale).transpose(0, 2, 1).reshape(n * d, -1)
        b_grad = (target / scale).reshape(-1)
        design = np.vstack(
            [
                a_value,
                np.sqrt(weight / (n * d)) * a_grad,
                np.sqrt(ridge) * np.eye(features.shape[1]),
            ]
        )
        values = np.r_[b_value, np.sqrt(weight / (n * d)) * b_grad, np.zeros(features.shape[1])]
        self.coefficients = np.linalg.lstsq(design, values, rcond=None)[0] * y_scale
        self.coefficients[0] += y_mean
