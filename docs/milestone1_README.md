# Differential Machine Learning — Independent Courant Reproduction

An independent Python implementation for the NYU Courant **Trends in Financial Data Science** final project, based on Brian Huge and Antoine Savine, *Differential Machine Learning* (2020). The planned learning implementation uses PyTorch. This repository currently implements **milestone 1: Bachelier Monte Carlo and analytical pricing benchmarks**.

**Status:** pricing and simulation only. No trained networks, pathwise derivative labels, autograd validation, differential PCA, differential regression, or reproduction of Figure 3 has been completed. Results produced here are independent experimental results, not numerical results copied from the paper.

## Research references

- [Original paper (SSRN)](https://ssrn.com/abstract=3591734)
- [Accessible paper, arXiv v4 (30 September 2020)](https://arxiv.org/abs/2005.02347v4)
- [Authors' demonstration notebooks](https://github.com/differential-machine-learning/notebooks)
- [Mathematical conventions and derivation](docs/mathematics.md)
- [Source provenance and reproduction boundaries](docs/references.md)

The source and tests here were written independently from the Gaussian model and pricing identities. The authors' notebooks are references, not a vendored dependency. This project is not affiliated with the authors.

## Repository structure

```text
configs/                        # Versioned experimental parameters and seeds
docs/
  mathematics.md                # Model, pricing formula, MC uncertainty
  references.md                 # Sources and distinctions from published results
  roadmap.md                    # Staged scope and validation gates
notebooks/
  01_bachelier_benchmarks.ipynb   # Executed mathematical walkthrough
requirements/
  lock-macos-arm64-py312.txt     # Exact validated environment (platform scoped)
results/milestone1/              # Generated CSV, JSON, PNG and SVG evidence
scripts/
  run_milestone1.py              # Reproducible command-line experiment
  execute_notebook.py            # Clean-kernel execution using this environment
src/differential_ml/
  bachelier.py                  # Model validation and exact call/put prices
  simulation.py                 # Exact terminal sampling and payoffs
  monte_carlo.py                # Streaming price/SE/CI estimation
  benchmark.py                  # Independent-state and convergence experiment
tests/                          # Pricing identities, quadrature, sampling checks
pyproject.toml                  # Installable src-layout package and tooling
.github/workflows/tests.yml     # Test/lint/notebook workflow for future GitHub use
```

Later milestones will add modules for labels, PyTorch networks, training, metrics, differential PCA and regression when their validation gates are reached; placeholder implementations are intentionally absent.

## Environment and quick start

Use **Python 3.12**. All milestone-1 calculations use NumPy float64 on CPU. The core library depends only on NumPy and SciPy; plotting, notebooks, development tools and PyTorch are optional installation groups. PyTorch is installed in the validated development environment in preparation for milestone 2, but is not used to price options here.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,notebooks,torch]'
python -m pytest
python scripts/run_milestone1.py
python scripts/execute_notebook.py
```

To recreate the **exact recorded macOS arm64/Python 3.12 environment**, use the platform-scoped lock instead of resolving dependency ranges:

```bash
python -m pip install -r requirements/lock-macos-arm64-py312.txt
python -m pip install --no-deps --no-build-isolation -e .
```

The lock records package versions, not wheel hashes or the OS/BLAS runtime. It is not a cross-platform lock. On other platforms, install the optional groups from `pyproject.toml`; that resolves supported versions but does not guarantee identical numeric bytes. The benchmark records the actual environment. Wall-clock timings vary even on the same machine.

Open the saved walkthrough with `python -m jupyterlab notebooks/01_bachelier_benchmarks.ipynb`. The execution script uses the active Python executable as the kernel; it does not depend on a globally installed kernel.

## Milestone 1: model and benchmarks

We model driftless forwards by

\[
F_T=F_0+\sqrt{T}LZ,\qquad Z\sim N(0,I),\qquad LL^\top=\Sigma.
\]

For weights \(w\), the basket is Gaussian with forward \(b=w^\top F_0\) and normal volatility \(\sigma_b=\sqrt{w^\top\Sigma w}\). Its call price is

\[
C=D\{(b-K)\Phi(d)+s\phi(d)\},\quad s=\sigma_b\sqrt T,\quad d=(b-K)/s.
\]

At zero maturity or zero basket volatility, the implementation returns discounted intrinsic value. Volatility is in **asset units per square root year**, not a percentage. `discount_factor` discounts cash flows; it does not add drift to the forward process. Negative forwards are valid under Bachelier.

```python
import numpy as np
from differential_ml import BachelierBasket, basket_price, monte_carlo_price

model = BachelierBasket(
    weights=[0.4, 0.6],
    volatilities=[15.0, 25.0],
    correlation=[[1.0, 0.3], [0.3, 1.0]],
)
exact = basket_price(model, [100.0, 100.0], strike=110.0, time_to_maturity=1.0)
estimate = monte_carlo_price(
    model, [100.0, 100.0], strike=110.0, time_to_maturity=1.0,
    n_paths=100_000, rng=np.random.default_rng(123),
)
print(exact, estimate.price, estimate.standard_error, estimate.confidence_interval())
```

The Monte Carlo estimator uses independent paths and stable batched sample moments. Its normal confidence interval is asymptotic. Deep out-of-the-money samples can contain no positive payoffs and return zero empirical standard error despite a positive true price. No variance reduction or time discretization is used.

## Reproduce the first experiment

```bash
python scripts/run_milestone1.py --config configs/milestone1.json --output results/milestone1
```

The configuration fixes seven assets, strike 110, one year to maturity and discount factor 1. Weights, volatilities and correlation are **our fixed benchmark choices**. This validates the infrastructure for Figure 3 without claiming to reproduce its learning results.

- **Independent-state accuracy:** 32 test states simulated from a separate seed root; 16,384 conditional pricing paths for each state. The state horizon is one year and the option has one additional year remaining. CSV rows retain all seven state inputs, analytical prices, MC prices, standard errors, intervals and runtimes.
- **Convergence:** 16 independent runs at each of 1,024, 4,096, 16,384 and 65,536 paths, evaluated at one fixed initial state. Reported RMSE is across repeats, not training error. A finite run need not improve monotonically.
- **Randomness:** separate recorded seed roots for states, conditional MC and convergence; spawned child streams per state/repeat. There is no training set in this milestone. Future training and validation streams must remain separate from these test states.
- **Metrics:** price RMSE and measured wall time. Greek RMSE and training sample size are explicitly `null` until the relevant milestones exist. MC path count is not a neural-network training sample count.

Outputs are `summary.json`, `test_state_prices.csv`, `convergence.csv`, `convergence_repeats.csv`, and the figure below. The notebook reruns the benchmark into the same destination; numerical results are seeded while timing fields are refreshed. Every displayed point is computed, with no hard-coded paper performance numbers.

![Independent milestone-1 validation](results/milestone1/bachelier_validation.png)

## Validation and next milestones

```bash
python -m pytest
python -m ruff check src tests scripts
python -m ruff format --check src tests scripts
python scripts/execute_notebook.py
```

Checks cover the at-the-money formula, independent Gaussian quadrature, put-call parity, zero time/volatility, negative forwards, singular covariance, covariance sampling, reproducible RNG, stable MC moments, and pricing error relative to sampling uncertainty. Six-standard-error sampling checks are regression diagnostics, not proofs or 95% coverage guarantees.

The [local validation record](docs/validation.md) documents executed checks and the notebook preview limitation. The staged [roadmap](docs/roadmap.md) defines milestone gates. Next: derive analytical basket deltas, generate payoff/pathwise labels, and compare float64 PyTorch autograd with those derivatives before implementing networks. Subsequent experiments will compare price RMSE, Greek RMSE, training sample size and runtime on independent test data.

No GitHub remote, push or publication is required to run this project. Publishing changes requires the project owner's approval.

## Citation

```bibtex
@article{huge2020differential,
  title={Differential Machine Learning},
  author={Huge, Brian and Savine, Antoine},
  year={2020},
  journal={arXiv preprint arXiv:2005.02347},
  url={https://arxiv.org/abs/2005.02347v4}
}
```
