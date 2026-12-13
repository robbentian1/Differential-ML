# Differential Machine Learning for Pricing and Portfolio Risk

Independent NYU Courant **Trends in Financial Data Science** graduate project based on [Huge & Savine (2020)](https://arxiv.org/abs/2005.02347v4).

**Research question:** does training on both values and input sensitivities improve pricing, Greeks, sample efficiency and portfolio scenario analysis relative to training on values alone?

This is a tested academic prototype with synthetic risk-neutral models, **not** a return-prediction or trading-alpha system. Differential Machine Learning here is unrelated to double/debiased ML. All saved numerical results were computed independently; none are presented as the authors' published results.

## Start here

**[Start here: Complete project results](notebooks/00_final_project_summary.ipynb)**

This fully executed notebook loads saved artifacts and presents the entire study without retraining.

- [Final report (PDF)](output/pdf/final_report.pdf) and [repository report](docs/final_report.md)
- [End-to-end teaching notebook](notebooks/02_end_to_end_project.ipynb)
- [Mathematical methodology](docs/methodology.md), [autocallable terms and worked payoffs](docs/autocallable_contract.md)
- [Presentation outline](docs/presentation_outline.md), [scope](docs/project_scope.md), [validation](docs/validation_final.md)
- [Original Bachelier notebook](notebooks/01_bachelier_benchmarks.ipynb), [historical milestone-1 README](docs/milestone1_README.md)

## Implemented

| Layer | Implementation |
|---|---|
| Benchmarks | Preserved seven-asset Bachelier; Black-Scholes call/put prices, deltas, vegas and rho; exact geometric-basket prices/Greeks |
| Simulation/products | Exact correlated GBM transitions; arithmetic/geometric basket calls/puts; normalized worst-of Europeans; discrete worst-of autocallable |
| Autocallable | Coupon-before-call ordering, terminal or observation-date knock-in, coupon memory, own-date cash-flow discounting; new issues only |
| Sensitivities | Pathwise PyTorch autograd for continuous Europeans; likelihood-ratio scores for discontinuous notes; paired finite-difference validation |
| Learning | Matched value-only/differential Softplus MLPs, train-only normalization, validation checkpoints, learning curves, quadratic baseline |
| Portfolio | Long/short quantities and multipliers, attribution, combined spot/vol/rate scenarios, changed exposures, proposed trade and bounded hedge comparison |
| Optional methods | Differential PCA and differential quadratic regression on the validated Bachelier problem |

The note's LR-trained Greeks remain **experimental**. Pricing and first-order estimator checks are implemented; high-variance labels do not guarantee uniformly accurate risk. Gamma/cross-Greeks, seasoned contracts, continuous barriers, local/stochastic volatility and market calibration are deferred.

## Setup and reproduce

Use **Python 3.12** and run from this repository directory:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,notebooks,torch,report]'
python -m pytest
python scripts/run_project.py
python scripts/build_materials.py
python scripts/execute_notebook.py notebooks/02_end_to_end_project.ipynb
```

The notebook reruns the complete laptop computation and report build. It refreshes `results/final/` and report timings. For an interactive teaching session:

```bash
python -m jupyterlab notebooks/02_end_to_end_project.ipynb
```

An editable scenario cell and a command-line interface support arbitrary simultaneous inputs:

```bash
python scripts/scenario.py --spots 90 95 100 --vol 0.30 --rate 0.02
```

This reports surrogate values/Greeks, not a new MC reference for every input. Use the validated pricing functions for independent checks, particularly outside the training domain. Load only this project's trusted local checkpoints.

To recreate the recorded **macOS arm64 / Python 3.12** package environment:

```bash
python -m pip install -r requirements/lock-macos-arm64-py312.txt
python -m pip install --no-deps --no-build-isolation -e .
```

The lock pins versions, not wheel hashes, OS or BLAS. Other platforms can resolve compatible dependency ranges from `pyproject.toml`; identical bytes are not guaranteed. Experiments run on CPU float64 with one PyTorch thread, record actual versions and use explicit independent seeds. No external data, credentials or GPU are required.

## Saved experiments and interpretation

`configs/demo.json` runs eight cases, training sizes 512/2,048 and seeds 11/29. GBM cases have 24 ordinary, 24 stressed and 24 boundary-focused test states; Bachelier has 128 independent test states. The representative learning sweep uses calls and a worst-of put, while pricing tests cover both option types.

Both networks share architecture, initialization, minibatches, epoch budget and validation price checkpoint criterion. Differential training incurs extra computation. GBM training targets average 8 noisy conditional path payoffs/gradients; Bachelier uses one path. Test shocks and market states are separate from training/validation. MC references use 32,768 paths/state and retain price/Greek standard errors; analytical references are used where available.

In the saved run, differential training at 2,048 states lowered mean price and delta RMSE in all eight cases. Shared-vega improvement was not universal. These are descriptive results over two seeds, not statistical significance or universal dominance. Portfolio scenarios retain material approximation errors. See the generated report for exact values, negative results, uncertainty, tails, regional behavior and computational cost.

![Matched error ratios](results/final/figures/accuracy_ratios.png)

Key evidence under `results/final/`:

- `metrics.csv`, `summary_metrics.csv`, `regional_summary.csv`, `sample_efficiency.csv`: both seeds, sample sizes, regions, per-asset deltas, vega/rho, tails and timings.
- `data/`: saved training/validation/test states, labels, MC reference uncertainties and model errors; `models/`: selected local checkpoints; `histories.json`: epoch curves.
- `greek_validation.csv`: LR/CRN comparison at five states and two bump sizes.
- `portfolio_*.csv`, `portfolio.json`: attribution, post-shock exposures, paired P&L uncertainty, proposed trade, hedge sizes/costs.
- `run.json`, `job.json`, `materials.json`, `seed_manifest.json`: resolved configuration, environment, measured stage costs and seed provenance.

Vega is per **1.0 decimal volatility** (multiply by 0.01 for one vol point); rho is per **1.0 rate** (multiply by 0.0001 for one bp). Worst-of payoffs use normalized performance units with explicit book multipliers. MC reference noise is included in observed errors. Runtime tables include label generation, fitting, price-and-Greek inference and reference cost; reported break-even throughput is an estimate, not a production guarantee.

## Optional larger runs

These configurations are supplied but **not executed** in the saved laptop study:

```bash
python scripts/run_project.py --config configs/large.json --output results/large
python scripts/run_project.py --config configs/figure3.json --output results/figure3
```

`large.json` increases sizes, seeds and reference paths. `figure3.json` uses seven Bachelier assets, four 20-unit Softplus layers, 1,024/65,536 training samples and 1,024 test states. Its fixed project covariance, validation and cosine schedule are disclosed differences from the authors' experiment; it is not an exact historical image reproduction. Larger runs increase time, disk and memory use substantially.

## Repository layout and checks

```text
src/differential_ml/   # Pricing, products, labels, learning, experiments, risk, reporting
configs/              # Laptop, larger, Figure-3-budget and preserved milestone-1 settings
scripts/              # Experiment runner, report build, notebook executor, scenario CLI
notebooks/            # Original benchmark + executed end-to-end teaching notebook
tests/                # Mathematical, simulation, contract, gradient and portfolio checks
results/              # Independent numerical evidence and figures
output/pdf/           # Final class report
docs/                 # Methods, contract, provenance, presentation and scope
requirements/         # Recorded platform-scoped environment
```

```bash
python -m pytest
python -m ruff check src tests scripts
python -m ruff format --check src tests scripts
python -m build --no-isolation
```

The tests cover analytical identities, simulation covariance/discounting, payoff event ordering, sensitivity units, fixed-noise/CRN derivative checks, differentiable gradient losses, normalization, replay, portfolio aggregation and optional methods. GitHub Actions runs tests/lint and the small diagnostic notebook after publication; no hosted CI result is claimed. Original reference documents, notebook and milestone-1 outputs remain preserved.

## References

- Huge, B. & Savine, A. (2020), [Differential Machine Learning](https://arxiv.org/abs/2005.02347v4), [SSRN](https://ssrn.com/abstract=3591734), [authors' notebooks](https://github.com/differential-machine-learning/notebooks).
- Broadie, M. & Glasserman, P. (1996), [Estimating Security Price Derivatives Using Simulation](https://doi.org/10.1287/mnsc.42.2.269), *Management Science* 42(2), 269-285.

The GBM note, LR labels and mixed equity-options book are independent extensions, not replicas of the paper's proprietary local-volatility or multi-currency examples. No GitHub changes are pushed without owner approval.
