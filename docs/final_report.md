# Differential Machine Learning for Derivatives Pricing and Portfolio Risk

NYU Courant - Trends in Financial Data Science | Independent research prototype | 12 December 2026

## Executive summary

Under the fixed synthetic configurations tested here, training on values and sensitivities improves mean held-out price RMSE in 8 of 8 cases and delta RMSE in 8 of 8 cases at 2,048 training states. Shared-vega improvement is not universal (6 of 7 GBM cases). Differential training at 512 states beats the standard network at 2,048 states for price RMSE in 2 of 8 cases. These are means across 2 seeds, not statistical significance claims or original paper results. [1]

The research question is answered positively within these tested cases, with qualifications: finite model capacity, derivative-label variance, stress extrapolation and reference Monte Carlo noise remain important. Autocallable differential results are experimental. A mixed-book scenario demonstration exposes nonlinear P&L missed by local first-order estimates; it does not establish trading alpha or production readiness. [1,2]

## Financial model and product definition

The preserved seven-asset Bachelier setup follows a driftless Gaussian model with fixed project weights/covariance, strike 110 and one-year maturity. It remains a replication benchmark rather than an exact match of Figure 3 numerical values. The independent extension uses risk-neutral correlated GBM, `dS_i/S_i=(r-q_i)dt+v*a_i*dW_i`, with continuous dividend yield 1%, positive prices, fixed relative volatilities and equicorrelation 0.35. Exact exponential transitions are sampled at contractual observation dates; there is no Euler discretization or continuous barrier monitoring. Discount every payment at its settlement date. [3]

Implemented products are vanilla calls/puts, arithmetic and geometric basket calls/puts, normalized worst-of Europeans, and a quarterly worst-of autocallable. The learning sweep uses representative calls and a worst-of put, rather than every product/option combination. The note pays an eligible 8% annualized coupon (70% barrier), then autocalled principal at the first three dates (100% barrier). At maturity a terminal-only 60% knock-in activates 1:1 downside participation, otherwise principal repays at par. Discrete knock-in and coupon memory are implemented and tested but not swept. See the complete worked contract specification in `autocallable_contract.md`.

## Learning and sensitivity methodology

Value-only learning fits conditional values. Differential learning also fits input gradients. Differentiating an already trained model is available for either method; it is not differential training. The financial model determines the pricing expectation and the network approximates it. This is unrelated to double/debiased machine learning.

Targets average 8 discounted path payoffs per GBM state; Bachelier uses one path. Continuous European payoffs admit pathwise/autograd labels under integrability and almost-sure differentiability. The discontinuous note uses full discrete-path likelihood-ratio scores and explicit discount derivatives, with a deterministic principal control variate. These are unbiased price-gradient estimators under this model, not derivatives of indicator functions holding the normal noise fixed. They can have high variance. Five representative states and two CRN finite-difference bump sizes were checked; paired standard errors are in the saved estimator-validation table. [4]

For train-only standardization, `z=(x-mu_x)/s_x`, `u=(y-mu_y)/s_y`, the gradient target is `g_z=g_x*s_x/s_y`. The differential objective adds training-RMS-normalized gradient error with fixed weight 1; `create_graph=True` preserves the parameter gradient of that loss. Both MLPs use three 32-unit Softplus layers, matched seeds/batches and 100 Adam/cosine epochs. Both select the best common validation price MSE, without test tuning. The value-only quadratic ridge baseline is also measured. [1,3]

## Independent experiments and results

Training sizes are [512, 2048]; model/data seeds are [11, 29]. GBM evaluation contains 24 ordinary, 24 stressed and 24 near-boundary states per case. Bachelier has 128 independent states. Arithmetic baskets span 1, 3 and 7 assets, but their distributions and independent draws change with dimension, so this is a robustness check, not an isolated causal dimension effect.

Black-Scholes and geometric-basket references are analytical. Remaining test prices/Greeks use 32,768 independent paths per state, with per-state standard errors. Errors against MC contain reference noise. Worst-of prices are in normalized performance units; most other prices are currency units. Vega is per 1.0 decimal shared volatility, not per 1%. [1]

| Case | Method | Price RMSE | Delta RMSE | Vega RMSE |
|---|---|---:|---:|---:|
| vanilla_d1 | standard | 0.7063 | 0.067317 | 7.1697 |
| vanilla_d1 | differential | 0.37686 | 0.036186 | 4.3274 |
| arithmetic_d3 | standard | 1.0606 | 0.02102 | 6.9329 |
| arithmetic_d3 | differential | 0.56145 | 0.012848 | 5.8987 |
| geometric_d3 | standard | 1.3482 | 0.024096 | 5.4213 |
| geometric_d3 | differential | 0.60153 | 0.010221 | 3.5027 |
| worst_d3 | standard | 0.016599 | 0.00041742 | 0.15757 |
| worst_d3 | differential | 0.0090376 | 0.00035751 | 0.12293 |
| autocallable_d3 | standard | 3.6414 | 0.12857 | 35.209 |
| autocallable_d3 | differential | 3.1389 | 0.11387 | 29.381 |
| arithmetic_d1 | standard | 1.1874 | 0.073337 | 10.469 |
| arithmetic_d1 | differential | 0.4597 | 0.027811 | 4.8417 |
| arithmetic_d7 | standard | 1.7967 | 0.017782 | 6.6379 |
| arithmetic_d7 | differential | 1.5765 | 0.01098 | 7.0239 |
| bachelier_d7 | standard | 0.46426 | 0.01222 | N/A |
| bachelier_d7 | differential | 0.14876 | 0.0038837 | N/A |

![Sample-size study](../results/final/figures/sample_efficiency.png)

![Price and Greek error ratios](../results/final/figures/accuracy_ratios.png)

The seven-asset GBM arithmetic basket is a useful counterexample to uniform improvement: shared vega can worsen even when price and delta improve. Regional tail/worst errors, per-asset deltas, both seeds and all fits remain in `metrics.csv`; the summary does not replace them. Two seeds are too few for general significance claims. [1]

## Runtime and amortization

The measured main experiment stage took 20.328 seconds on macOS-26.7.3-arm64-arm-64bit, CPU float64 with 1 PyTorch thread(s). It includes the full sample-size/method sweep and shared maximum-size datasets, not just one fit. Greek validation, portfolio reference work and material generation have separate recorded costs. Per-fit tables distinguish value/joint label generation, validation, training, inference and reference time. Inference includes prices and input Greeks. [1]

A per-fit break-even estimate includes the actual shared maximum-data cost plus validation and training, divided by measured per-state reference/inference savings. No benefit is asserted if that denominator is nonpositive. Analytical pricing is already extremely cheap; MC comparisons include their Greek computation and Python batching choices. These throughput measurements are environment-dependent, not production speed guarantees.

## Portfolio applications

The five-instrument long/short book aggregates `quantity * multiplier * unit_price` and the same scaled gradients. It includes explicit worst-of multiplier 100, shares market inputs, and stores instrument attribution and post-shock risk. A proposed +3 worst-of-put trade changes model value by 50.156; costs/premium financing are separate from mark-to-market. [2]

Under the simultaneous combined stress, reference P&L is 141.776 with paired MC SE 0.472, while the local reference delta/vega/rho estimate gives 56.460. Differential full revaluation gives 144.046; its approximation error is 2.270. Other scenarios still show material surrogate errors. This is evidence of a useful approximation workflow, not exact pricing. [2]

![Portfolio scenario revaluation](../results/final/figures/portfolio_scenarios.png)

Stocks alone remove the selected deltas but leave common vega. Adding an ATM call can remove those targeted first-order risks subject to fractional +/-250 bounds, at the reported premium/transaction cost assumptions. It materially changes untargeted rho: inspect `portfolio.json`. There is no dynamic hedging backtest, gamma hedge, integer-lot constraint or cost-optimal execution claim. The scenarios revalue new issues instantaneously with fixed references; seasoned notes require historical contract state.

## Focused optional methods

Differential PCA whitens inputs and diagonalizes the **uncentered** gradient second moment, preserving constant linear risk. On the saved Bachelier datasets it reduces seven inputs to 1 relevant direction, aligned with the basket weights (absolute cosine 1.0000000000). Differential quadratic least squares is compared on the same data in `differential_regression.csv`. These are completed controlled checks, not a full high-dimensional portfolio factor study. [5]

## Limitations and conclusion

The evidence supports the value of first-order labels for these finite synthetic problems, with weaker conclusions for high-variance LR-trained barrier products. It does not show universal dominance, calibrated market accuracy, accurate second derivatives or profitable trading. Gamma/cross-Greeks require separate validation. The large configuration and exact Figure-3-budget configuration are provided but were not executed in this laptop study. Full local-volatility autocallables, continuous barriers, Asian options, stochastic volatility, seasoned notes, conditional cross-contract models and real-market calibration were deferred to protect validation quality and presentation coherence.

## Evidence and references

[1] `results/final/run.json`, `metrics.csv`, `summary_metrics.csv`, `histories.json`, `seed_manifest.json` and saved `.npz` split/reference/error arrays. Configuration: `configs/demo.json`. All reported experiments are independent project results.

[2] `results/final/portfolio_scenarios.csv`, `portfolio_attribution.csv`, `portfolio_exposures.csv` and `portfolio.json`. Reference paths and scenario seeds are recorded there; base/scenario P&L uncertainty uses paired paths.

[3] Huge, B. and Savine, A. (2020), *Differential Machine Learning*, arXiv:2005.02347v4, https://arxiv.org/abs/2005.02347v4. Authors' demonstration repository: https://github.com/differential-machine-learning/notebooks. Our GBM autocallable, LR labels and mixed equity-options book are independent extensions, not the paper's proprietary examples.

[4] Broadie, M. and Glasserman, P. (1996), *Estimating Security Price Derivatives Using Simulation*, Management Science 42(2), 269-285, https://doi.org/10.1287/mnsc.42.2.269. Numerical evidence: `results/final/greek_validation.csv` and `greek_validation_summary.json`. LR scores are derived specifically for this project's discrete GBM in `methodology.md`.

[5] `results/final/differential_pca.json` and `differential_regression.csv`; source: `reduction.py` and `extensions.py`. The paper's appendices and follow-up work motivate differential PCA/regression; implementation and results here are independent.

Reproduce the full local workflow with `python scripts/run_project.py`, then `python scripts/build_materials.py` and `python scripts/execute_notebook.py notebooks/02_end_to_end_project.ipynb`. See the README for setup, tests and larger optional configurations.
