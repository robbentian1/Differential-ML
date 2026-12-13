"""Comparable value-only/differential smooth MLPs with train-only scaling."""

import copy
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch
from torch import nn


class MLP(nn.Module):
    def __init__(self, dimension, width=32, depth=3):
        super().__init__()
        layers = [nn.Linear(dimension, width), nn.Softplus()]
        for _ in range(depth - 1):
            layers.extend([nn.Linear(width, width), nn.Softplus()])
        layers.append(nn.Linear(width, 1))
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x).squeeze(-1)


@dataclass
class Surrogate:
    network: MLP
    x_mean: np.ndarray
    x_scale: np.ndarray
    y_mean: float
    y_scale: float
    history: list
    training_seconds: float
    best_epoch: int

    def predict(self, states):
        z = torch.tensor(
            (np.asarray(states) - self.x_mean) / self.x_scale,
            dtype=torch.float64,
            requires_grad=True,
        )
        y = self.network(z)
        (g,) = torch.autograd.grad(y.sum(), z)
        return (
            y.detach().numpy() * self.y_scale + self.y_mean,
            g.detach().numpy() * self.y_scale / self.x_scale,
        )

    def save(self, path):
        torch.save(
            {
                "weights": self.network.state_dict(),
                "x_mean": self.x_mean,
                "x_scale": self.x_scale,
                "y_mean": self.y_mean,
                "y_scale": self.y_scale,
                "best_epoch": self.best_epoch,
                "history": self.history,
            },
            path,
        )

    @classmethod
    def load(cls, path):
        """Load only trusted checkpoints generated locally by this project."""
        state = torch.load(path, map_location="cpu", weights_only=False)
        weights = state["weights"]
        width, dimension = weights["layers.0.weight"].shape
        depth = sum(key.endswith("weight") for key in weights) - 1
        network = MLP(dimension, width, depth).double()
        network.load_state_dict(weights)
        network.eval()
        return cls(
            network,
            state["x_mean"],
            state["x_scale"],
            state["y_mean"],
            state["y_scale"],
            state["history"],
            0.0,
            state["best_epoch"],
        )


def fit(
    x,
    y,
    gradient,
    validation,
    *,
    differential,
    seed=1,
    epochs=100,
    batch_size=256,
    width=32,
    depth=3,
    learning_rate=0.003,
    differential_weight=1.0,
):
    """Same initialization, batches, architecture, epochs and selection rule per pair.

    z=(x-mu_x)/s_x, u=(y-mu_y)/s_y => du/dz = g*s_x/s_y.
    Each derivative residual is scaled by its training RMS. Softplus preserves
    smooth first derivatives. create_graph=True is essential: the derivative loss
    must itself differentiate w.r.t. network parameters. Checkpoints minimize the
    same validation PRICE error for both methods; no test data enter this function.
    """
    start = perf_counter()
    x, y, gradient = np.asarray(x), np.asarray(y), np.asarray(gradient)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    x_mean, x_scale = x.mean(0), np.maximum(x.std(0), 1e-8)
    y_mean, y_scale = float(y.mean()), max(float(y.std()), 1e-8)
    z = torch.tensor((x - x_mean) / x_scale, dtype=torch.float64)
    target = torch.tensor((y - y_mean) / y_scale, dtype=torch.float64)
    derivatives = torch.tensor(gradient * x_scale / y_scale, dtype=torch.float64)
    derivative_scale = torch.sqrt((derivatives**2).mean(0)).clamp(min=0.05)
    vx, vy = validation
    vz = torch.tensor((vx - x_mean) / x_scale, dtype=torch.float64)
    vt = torch.tensor((vy - y_mean) / y_scale, dtype=torch.float64)
    network = MLP(x.shape[1], width, depth).double()
    optimizer = torch.optim.Adam(network.parameters(), lr=learning_rate)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, epochs, eta_min=learning_rate / 20
    )
    best_score, best_weights, best_epoch = float("inf"), None, 0
    history = []
    weight = differential_weight if differential else 0
    for epoch in range(epochs):
        network.train()
        loss_sum = 0
        for indices in np.array_split(
            rng.permutation(len(x)), max(1, int(np.ceil(len(x) / batch_size)))
        ):
            batch = z[indices].detach().requires_grad_(differential)
            prediction = network(batch)
            loss = ((prediction - target[indices]) ** 2).mean()
            if differential:
                (predicted_gradient,) = torch.autograd.grad(
                    prediction.sum(), batch, create_graph=True
                )
                loss = (
                    loss
                    + weight
                    * (((predicted_gradient - derivatives[indices]) / derivative_scale) ** 2).mean()
                )
            loss = loss / (1 + weight)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(indices)
        schedule.step()
        network.eval()
        with torch.no_grad():
            score = float(((network(vz) - vt) ** 2).mean())
        history.append(
            {
                "epoch": epoch + 1,
                "train_objective": loss_sum / len(x),
                "validation_price_mse_normalized": score,
            }
        )
        if score < best_score:
            best_score, best_weights, best_epoch = (
                score,
                copy.deepcopy(network.state_dict()),
                epoch + 1,
            )
    network.load_state_dict(best_weights)
    return Surrogate(
        network, x_mean, x_scale, y_mean, y_scale, history, perf_counter() - start, best_epoch
    )


class QuadraticRegression:
    """Value-only degree-2 ridge baseline in the same standardized inputs."""

    def __init__(self, x, y, ridge=1e-5):
        self.mean, self.scale = x.mean(0), np.maximum(x.std(0), 1e-8)
        z = (x - self.mean) / self.scale
        self.pairs = [(i, j) for i in range(z.shape[1]) for j in range(i, z.shape[1])]
        design, _ = self.features(z)
        penalty = ridge * np.eye(design.shape[1])
        penalty[0, 0] = 0
        self.coefficients = np.linalg.solve(design.T @ design + penalty, design.T @ y)

    def features(self, z):
        n, d = z.shape
        features = np.column_stack([np.ones(n), z, *[z[:, i] * z[:, j] for i, j in self.pairs]])
        gradients = np.zeros((n, features.shape[1], d))
        gradients[:, 1 : d + 1, :] = np.eye(d)
        for k, (i, j) in enumerate(self.pairs, start=d + 1):
            gradients[:, k, i] += z[:, j]
            gradients[:, k, j] += z[:, i]
        return features, gradients

    def predict(self, x):
        features, gradients = self.features((x - self.mean) / self.scale)
        return features @ self.coefficients, np.einsum(
            "nkd,k->nd", gradients, self.coefficients
        ) / self.scale
