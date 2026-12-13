"""Predeclared, independent experiment cases and reproducible sample-size sweeps."""

import csv
import hashlib
import json
import os
import platform
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.special import ndtr

from differential_ml.bachelier import BachelierBasket, basket_price
from differential_ml.gbm import GBM, black_scholes, geometric_basket
from differential_ml.labels import dataset, estimate
from differential_ml.learning import QuadraticRegression, fit
from differential_ml.products import Autocallable, European


def write_csv(path, rows):
    if not rows:
        return
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, content):
    Path(path).write_text(json.dumps(content, indent=2, allow_nan=False) + "\n")


@dataclass
class Case:
    name: str
    model: object
    product: object
    scale: float = 100.0

    @property
    def bachelier(self):
        return isinstance(self.model, BachelierBasket)

    @property
    def d(self):
        return self.model.n_assets if self.bachelier else self.model.dimension

    def states(self, n, seed, region="train"):
        rng = np.random.default_rng(seed)
        if self.bachelier:
            x = 100 + rng.normal(size=(n, self.d)) @ self.model.diffusion_factor.T
            return x
        low, high = (0.65, 1.35) if region == "train" else (0.8, 1.2)
        spots = 100 * rng.uniform(low, high, size=(n, self.d))
        vol = rng.uniform(0.12, 0.4, n)
        rate = rng.uniform(-0.01, 0.08, n)
        if region == "stress":
            sign = rng.choice([-1, 1], (n, 1))
            spots = 100 * (1 + sign * rng.uniform(0.25, 0.45, (n, self.d)))
            vol = rng.uniform(0.35, 0.5, n)
            rate = rng.uniform(-0.02, 0.10, n)
        elif region == "near_boundary":
            if isinstance(self.product, Autocallable):
                level = rng.choice([0.6, 0.7, 1.0], n) + rng.uniform(-0.005, 0.005, n)
                spots = 100 * (level[:, None] + rng.uniform(0, 0.08, (n, self.d)))
                spots[:, 0] = 100 * level
            else:
                spots = rng.uniform(95, 105, (n, self.d))
            vol = rng.uniform(0.15, 0.35, n)
        return np.column_stack([spots, vol, rate])

    def labels(self, states, n_inner, seed, method="auto"):
        if not self.bachelier:
            return dataset(self.model, self.product, states, n_inner, seed, method)
        rng = np.random.default_rng(seed)
        noise = rng.normal(size=(len(states), n_inner, self.d))
        terminal = states[:, None, :] + noise @ self.model.diffusion_factor.T
        basket = terminal @ self.model.weights
        values = np.maximum(basket - 110, 0)
        gradient = (basket > 110)[:, :, None] * self.model.weights
        return values.mean(1), gradient.mean(1)

    def reference(self, states, n_paths, seed):
        start = perf_counter()
        if self.bachelier:
            y = basket_price(self.model, states, 110, 1)
            probability = ndtr((states @ self.model.weights - 110) / self.model.basket_volatility)
            g = probability[:, None] * self.model.weights
            se, gse = np.zeros_like(y), np.zeros_like(g)
        elif isinstance(self.product, European) and self.product.kind == "vanilla":
            p = self.product
            bs = black_scholes(
                states[:, p.asset],
                p.strike,
                states[:, -2] * self.model.relative_vols[p.asset],
                p.maturity,
                states[:, -1],
                self.model.dividends[p.asset],
                p.option,
            )
            y = bs["price"]
            g = np.zeros_like(states)
            g[:, p.asset] = bs["delta"]
            g[:, -2] = bs["vega"] * self.model.relative_vols[p.asset]
            g[:, -1] = bs["rho"]
            se, gse = np.zeros_like(y), np.zeros_like(g)
        elif isinstance(self.product, European) and self.product.kind == "geometric":
            p = self.product
            y, g = geometric_basket(self.model, states, p.weights, p.strike, p.maturity, p.option)
            se, gse = np.zeros_like(y), np.zeros_like(g)
        else:
            children = np.random.SeedSequence(seed).spawn(len(states))
            estimates = [
                estimate(self.model, self.product, s, n_paths, child)
                for s, child in zip(states, children, strict=True)
            ]
            y = np.array([e.price for e in estimates])
            g = np.array([e.gradient for e in estimates])
            se = np.array([e.price_se for e in estimates])
            gse = np.array([e.gradient_se for e in estimates])
        return y, g, se, gse, perf_counter() - start


def make_cases(names, root):
    cases = []
    for name in names:
        kind, dim = name.rsplit("_d", 1)
        d = int(dim)
        if kind == "bachelier":
            c = json.loads((Path(root) / "configs/milestone1.json").read_text())
            model = BachelierBasket(
                c["weights"],
                c["volatilities"],
                (1 - c["equicorrelation"]) * np.eye(d) + c["equicorrelation"] * np.ones((d, d)),
            )
            cases.append(Case(name, model, None))
            continue
        model = GBM(0.65 * np.eye(d) + 0.35 * np.ones((d, d)), np.ones(d), np.full(d, 0.01))
        if kind == "autocallable":
            product = Autocallable(references=(100.0,) * d)
        else:
            product = European(
                kind=kind,
                option="put" if kind == "worst" else "call",
                strike=1 if kind == "worst" else 100,
                weights=(1 / d,) * d,
                references=(100.0,) * d,
            )
        cases.append(Case(name, model, product, 1.0 if kind == "worst" else 100.0))
    return cases


def metrics(case, predicted, gradient, truth, truth_g, se, gse):
    error, gerror = predicted - truth, gradient - truth_g
    delta_columns = slice(None) if case.bachelier else slice(0, case.d)
    result = {
        "price_rmse": float(np.sqrt(np.mean(error**2))),
        "price_rmse_fraction_contract_scale": float(np.sqrt(np.mean(error**2)) / case.scale),
        "price_p95_abs_error": float(np.quantile(abs(error), 0.95)),
        "price_max_abs_error": float(np.max(abs(error))),
        "delta_rmse": float(np.sqrt(np.mean(gerror[:, delta_columns] ** 2))),
        "vega_rmse": None if case.bachelier else float(np.sqrt(np.mean(gerror[:, -2] ** 2))),
        "rho_rmse": None if case.bachelier else float(np.sqrt(np.mean(gerror[:, -1] ** 2))),
        "reference_price_se_rms": float(np.sqrt(np.mean(se**2))),
        "reference_delta_se_rms": float(np.sqrt(np.mean(gse[:, delta_columns] ** 2))),
        "reference_vega_se_rms": None
        if case.bachelier
        else float(np.sqrt(np.mean(gse[:, -2] ** 2))),
        "price_noise_adjusted_rmse_diagnostic": float(np.sqrt(max(0, np.mean(error**2 - se**2)))),
    }
    for j in range(case.d):
        result[f"delta_{j}_rmse"] = float(np.sqrt(np.mean(gerror[:, j] ** 2)))
    # A uniform table schema across dimensions supports ordinary CSV tools.
    return result


def run_experiments(config_path, output_dir, root):
    start_job = perf_counter()
    config_path, output = Path(config_path), Path(output_dir)
    config = json.loads(config_path.read_text())
    torch.set_num_threads(config["threads"])
    torch.use_deterministic_algorithms(True)
    output.mkdir(parents=True, exist_ok=True)
    (output / "models").mkdir(exist_ok=True)
    (output / "data").mkdir(exist_ok=True)
    cases = make_cases(config["cases"], root)
    rows, histories, manifest = [], {}, {}
    selected = {}
    for case_index, case in enumerate(cases):
        base = config["root_seed"] + 100_000 * case_index
        count = config["test_states_per_region"]
        if case.bachelier:
            test_x = case.states(config["bachelier_test_states"], base + 1, "ordinary")
            regions = np.array(["ordinary"] * len(test_x))
        else:
            regions = np.repeat(["ordinary", "stress", "near_boundary"], count)
            test_x = np.concatenate(
                [
                    case.states(count, base + 1 + i, region)
                    for i, region in enumerate(["ordinary", "stress", "near_boundary"])
                ]
            )
        truth, truth_g, se, gse, reference_seconds = case.reference(
            test_x, config["reference_paths"], base + 10
        )
        np.savez_compressed(
            output / "data" / f"{case.name}_test.npz",
            x=test_x,
            regions=regions,
            price=truth,
            gradient=truth_g,
            price_se=se,
            gradient_se=gse,
        )
        manifest[case.name] = {
            "test_states": [base + 1, base + 2, base + 3],
            "reference_shocks": base + 10,
            "training": [],
            "contract": None if case.bachelier else asdict(case.product),
            "covariance_or_correlation": (
                case.model.covariance if case.bachelier else case.model.correlation
            ).tolist(),
        }
        for seed in config["seeds"]:
            train_root = base + 1000 + seed * 10
            max_n = max(config["train_sizes"])
            x = case.states(max_n, train_root)
            vx = case.states(config["validation_states"], train_root + 1)
            label_start = perf_counter()
            y, g = case.labels(x, 1 if case.bachelier else config["training_inner"], train_root + 2)
            joint_label_seconds = perf_counter() - label_start
            label_start = perf_counter()
            vy, _ = case.labels(vx, config["validation_inner"], train_root + 3, method="price")
            validation_seconds = perf_counter() - label_start
            value_start = perf_counter()
            y_value, _ = case.labels(
                x, 1 if case.bachelier else config["training_inner"], train_root + 2, method="price"
            )
            value_label_seconds = perf_counter() - value_start
            np.testing.assert_allclose(y, y_value, atol=1e-12)
            manifest[case.name]["training"].append(
                {
                    "model_seed": seed,
                    "state_seed": train_root,
                    "validation_state_seed": train_root + 1,
                    "label_seed": train_root + 2,
                    "validation_label_seed": train_root + 3,
                    "labelled_states": max_n,
                    "inner_paths": 1 if case.bachelier else config["training_inner"],
                }
            )
            np.savez_compressed(
                output / "data" / f"{case.name}_seed{seed}_train.npz",
                x=x,
                y=y,
                gradient=g,
                validation_x=vx,
                validation_y=vy,
            )
            # Exact disjointness is checked in addition to distinct seed roles.
            assert not set(map(tuple, x)) & set(map(tuple, test_x))
            assert not set(map(tuple, x)) & set(map(tuple, vx))
            for n in config["train_sizes"]:
                models = []
                for method in ("standard", "differential"):
                    surrogate = fit(
                        x[:n],
                        y[:n],
                        g[:n],
                        (vx, vy),
                        differential=method == "differential",
                        seed=seed,
                        epochs=config["epochs"],
                        batch_size=config["batch_size"],
                        width=config["width"],
                        depth=config["depth"],
                        learning_rate=config["learning_rate"],
                        differential_weight=config["differential_weight"],
                    )
                    key = f"{case.name}_{method}_seed{seed}_n{n}"
                    surrogate.save(output / "models" / f"{key}.pt")
                    histories[key] = surrogate.history
                    models.append(
                        (method, surrogate, surrogate.training_seconds, surrogate.best_epoch)
                    )
                    if seed == config["seeds"][0] and n == max_n:
                        selected[(case.name, method)] = surrogate
                tick = perf_counter()
                regression = QuadraticRegression(x[:n], y[:n])
                models.append(("quadratic", regression, perf_counter() - tick, None))
                for method, surrogate, train_seconds, best_epoch in models:
                    predicted, gradient = surrogate.predict(test_x)
                    inference_times = []
                    for _ in range(5):
                        tick = perf_counter()
                        surrogate.predict(test_x)
                        inference_times.append(perf_counter() - tick)
                    inference_seconds = float(np.median(inference_times))
                    errors = {
                        "x": test_x,
                        "regions": regions,
                        "predicted": predicted,
                        "gradient": gradient,
                        "price_error": predicted - truth,
                        "gradient_error": gradient - truth_g,
                    }
                    np.savez_compressed(
                        output / "data" / f"{case.name}_{method}_seed{seed}_n{n}_errors.npz",
                        **errors,
                    )
                    for region in ["all", *dict.fromkeys(regions.tolist())]:
                        mask = (
                            np.ones(len(regions), dtype=bool)
                            if region == "all"
                            else regions == region
                        )
                        result = metrics(
                            case,
                            predicted[mask],
                            gradient[mask],
                            truth[mask],
                            truth_g[mask],
                            se[mask],
                            gse[mask],
                        )
                        row = dict(
                            case=case.name,
                            assets=case.d,
                            method=method,
                            model_seed=seed,
                            training_states=n,
                            region=region,
                            test_states=int(mask.sum()),
                            label_method="pathwise"
                            if case.bachelier
                            else (
                                "likelihood_ratio_experimental"
                                if isinstance(case.product, Autocallable)
                                else "pathwise_autograd"
                            ),
                            **result,
                            training_seconds=train_seconds,
                            best_epoch=best_epoch,
                            joint_label_seconds_max_dataset=joint_label_seconds,
                            value_label_seconds_max_dataset=value_label_seconds,
                            validation_label_seconds=validation_seconds,
                            labelled_states=max_n,
                            inference_seconds_test_batch=inference_seconds,
                            reference_seconds_test_batch=reference_seconds,
                        )
                        cost = (
                            joint_label_seconds if method == "differential" else value_label_seconds
                        )
                        saving = (reference_seconds - inference_seconds) / len(test_x)
                        row["break_even_evaluations_timing_estimate"] = (
                            (cost + validation_seconds + train_seconds) / saving
                            if saving > 0
                            else None
                        )
                        rows.append(row)
                print(f"{case.name}: seed {seed}, n={n} complete", flush=True)
        # Persist after each case so a long optional sweep can be inspected incrementally.
        fields = sorted(set().union(*(r.keys() for r in rows)))
        write_csv(output / "metrics.csv", [{k: r.get(k) for k in fields} for r in rows])
        write_json(output / "histories.json", histories)
        write_json(output / "seed_manifest.json", manifest)
    write_json(
        output / "run.json",
        {
            "result_origin": (
                "independent synthetic research prototype; not original paper numerical results"
            ),
            "config": config,
            "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
            "total_experiment_seconds": perf_counter() - start_job,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "packages": {p: version(p) for p in ("numpy", "scipy", "torch", "matplotlib")},
            "threads": torch.get_num_threads(),
            "thread_environment": {
                k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")
            },
            "dtype": "float64",
            "device": "cpu",
            "validation_selection": "common validation price MSE",
            "test_reference_paths": config["reference_paths"],
            "uncertainty": (
                "MC-reference errors include simulation noise; standard errors saved per state"
            ),
            "cost_scope": (
                "Sweep shares max-size datasets; each row reports their actual cost, "
                "not an estimated small-size label time."
            ),
        },
    )
    return cases, selected, rows
