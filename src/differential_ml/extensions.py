"""Small, completed optional-method check on the preserved Bachelier problem."""

from pathlib import Path
from time import perf_counter

import numpy as np

from differential_ml.experiments import write_csv, write_json
from differential_ml.learning import QuadraticRegression
from differential_ml.reduction import DifferentialPCA, DifferentialQuadratic


def run_extensions(output):
    output = Path(output)
    files = sorted((output / "data").glob("bachelier_d7_seed*_train.npz"))
    if not files:
        return
    test = np.load(output / "data/bachelier_d7_test.npz")
    rows, pca_rows = [], []
    for path in files:
        data = np.load(path)
        x, y, g = data["x"], data["y"], data["gradient"]
        start = perf_counter()
        reduction = DifferentialPCA(x, g)
        seconds = perf_counter() - start
        # In this basket model all nonzero pathwise labels equal the basket weights.
        expected = g[np.linalg.norm(g, axis=1) > 0][0]
        direction = reduction.projection[:, 0]
        cosine = abs(direction @ expected) / (np.linalg.norm(direction) * np.linalg.norm(expected))
        pca_rows.append(
            {
                "dataset": path.name,
                "input_dimension": x.shape[1],
                "relevant_dimension": reduction.projection.shape[1],
                "basket_direction_abs_cosine": float(cosine),
                "fit_seconds": seconds,
                "relative_relevance": (reduction.relevance / reduction.relevance.sum()).tolist(),
            }
        )
        for method in ("quadratic", "differential_quadratic"):
            start = perf_counter()
            regression = (
                QuadraticRegression(x, y)
                if method == "quadratic"
                else DifferentialQuadratic(x, y, g)
            )
            seconds = perf_counter() - start
            py, pg = regression.predict(test["x"])
            rows.append(
                {
                    "dataset": path.name,
                    "method": method,
                    "training_states": len(x),
                    "price_rmse": float(np.sqrt(np.mean((py - test["price"]) ** 2))),
                    "delta_rmse": float(np.sqrt(np.mean((pg - test["gradient"]) ** 2))),
                    "fit_seconds": seconds,
                }
            )
    write_csv(output / "differential_regression.csv", rows)
    write_json(output / "differential_pca.json", pca_rows)
