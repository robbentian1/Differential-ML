# Incremental project roadmap

Work stops at each milestone for validation before the next implementation begins. Only milestone 1 is currently implemented. Do not infer completion from the planned filenames below.

| Milestone | Scope | Validation gate |
| --- | --- | --- |
| 1 | Correlated Bachelier model; exact simulation; call/put analytical prices; MC uncertainty; clean environment, tests, notebook and figures | Identities and Gaussian quadrature pass; sample covariance and seeded MC agree within stated statistical tolerances; notebook executes |
| 2 | Analytical basket deltas; payoff and pathwise derivative datasets; float64 PyTorch autograd | Hold randomness fixed for differentiation; compare analytical pathwise labels with autograd away from the payoff kink; compare expected labels with exact deltas; separate state and shock streams for training/validation/test |
| 3 | Standard and differential PyTorch networks; train-only normalization; loss scaling | Verify input gradients and higher-order gradient flow needed to train on derivatives; deterministic small diagnostic; independent held-out pricing/Greek evaluation |
| 4 | Seven-asset Figure 3 design: 1,024 and 65,536 training labels, 1,024 independent test states, documented softplus architecture and optimizer schedule | Compare price and Greek RMSE, data generation/training/inference time and seeds; retain realized weights/covariance and distinguish reproduced from published results |
| 5 | Differential PCA and differential polynomial regression | Recover the basket direction up to sign in controlled data; verify derivative transformations; compare against ordinary PCA/regression on common splits |
| 6 | Independent robustness study: multiple seeds, sample sizes, volatility/correlation changes, derivative noise and extrapolation | Predeclare contrasts; repeat runs; report dispersion and failures; keep tuning off test data; use common held-out datasets for model comparisons |
| 7 | Final figures, write-up, README and reproducibility audit | Recreate from a clean environment; trace claims to saved runs; document limitations; GitHub push only with owner approval |

## Metric and runtime protocol for later milestones

- Price RMSE: square root of mean squared error against analytical conditional prices over independent test states.
- Greek RMSE: square root of mean squared errors across test states and asset delta components; report per-asset values as well so aggregation does not hide poor components. Fix weighting and physical-unit scaling before comparisons.
- Training size: number of state/payoff pairs, plus explicit count of derivative components; not a count of hidden nested-pricing paths.
- Runtime: separately record data simulation, derivative-label generation, preprocessing, training and inference. Save device, dtype, thread settings, package versions and timing protocol; synchronize accelerators before timing.
- Fairness: use matched datasets/splits and model capacity; fit normalization on training data only; disclose early stopping and hyperparameter budgets. Do not tune on the test set.
- Provenance: save resolved parameters, all seeds and split identities, metrics, convergence histories and checkpoints. Label paper numbers as published references and project numbers as independently reproduced.

The future studies above are plans, not implemented experiments or evidence for conclusions.

---

Historical note, 12 December 2026: the table above records the original milestone-1 plan and is preserved for provenance. The user's later request authorized the full research extension. Current implemented/tested/deferred status is in [project_scope.md](project_scope.md), with experiment results in [final_report.md](final_report.md).
