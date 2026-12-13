# Full-project validation record

Local validation: **12 December 2026**, macOS arm64, Python 3.12.13, CPU float64. Exact package versions are recorded in the platform-scoped lock and numerical run metadata. This record describes the independent prototype, not the authors' implementation.

## Tests and packaging

- `python -m pytest -q`: **83 passed**, including the original 49 milestone-1 tests.
- Ruff lint and formatting checks passed across `src`, `tests` and `scripts`.
- Editable installation succeeded; `pip check` reported no broken requirements.
- Source distribution and wheel builds succeeded locally. GitHub Actions was updated to install the required extras, but no hosted CI run or GitHub push has occurred.

The new tests cover known BS prices and Greek units, BS analytic-versus-MC/pathwise/LR derivatives, geometric-basket closed-form/MC agreement, exact lognormal transition covariance, invalid correlation/contract parameters, autocall event ordering, coupon memory, terminal/discrete knock-in, capital-loss examples, LR discount derivatives, paired LR/CRN checks, fixed-noise European autograd, gradient-loss parameter backpropagation, chain rules, deterministic model replay, quadratic/differential regression, PCA basket-direction recovery, portfolio quantity/multiplier/mapping and hedge bounds.

## Executed experiments

The laptop configuration completed eight cases, two training sizes and two seeds: **64 neural-network fits** plus 32 quadratic baselines. The teaching notebook independently reran the complete computation. It reproduced the seeded numerical evidence; timing fields changed, as expected.

- Cases: vanilla d1; arithmetic d1/d3/d7; geometric d3; worst-of put d3; autocallable d3; preserved Bachelier d7.
- Training sizes: 512 and 2,048 states. GBM labels average 8 paths/state; Bachelier uses one. Each seed has independent validation states/shocks. Same data and initialization/batch order are used within each standard/differential pair.
- Test: 72 states per GBM case across ordinary/stress/boundary regions, 128 independent Bachelier states. Analytical BS/geometric references or 32,768 independent MC paths/state with price/Greek SE.
- Estimator validation: 131,072 paths/state at five ordinary/stressed/near-barrier note states and two CRN bump sizes. The largest paired-standardized discrepancy across the saved checks was approximately 2.732. This supports the implementation locally; it is not a uniform guarantee of low-noise note Greeks.
- Portfolio: five long/short instruments, six simultaneous scenarios including the base state, 131,072 paths per instrument/scenario. Paired base/shock streams provide P&L SE. Attribution, changed exposures, proposed trade and constrained static hedges are saved.
- Optional-method checks: differential PCA and differential quadratic regression on saved Bachelier datasets; PCA recovered one relevant basket direction in each seed.

Results are in `results/final/`; raw splits, labels, references, uncertainty, checkpoints, errors, histories and seed manifests remain inspectable. The laptop run supports improvements in mean price/delta error across its cases while retaining a negative seven-asset vega comparison and substantial stress/scenario errors. No statistical significance, exact Monte Carlo reference, universal superiority or trading-profit claim is made.

## Notebook, report and interface

- `notebooks/02_end_to_end_project.ipynb`: nbformat validated; **all 10 code cells executed top-to-bottom** in a fresh local Jupyter kernel; no saved error outputs. It regenerated experiments, the report and figures rather than relying on hidden notebook state.
- Saved text/tables were reconciled with the CSV/JSON evidence; the generated figures were visually inspected. The full native notebook/browser layout was not inspected; execution and direct output checks are the verified claims. Open with JupyterLab for a native layout review.
- `output/pdf/final_report.pdf`: **nine pages**, rendered to PNG with Poppler and visually inspected, including labels, table widths, captions and footer/page numbering. No clipping or missing figures was observed. Text extraction also succeeded.
- `scripts/scenario.py --spots 90 95 100 --vol .30 --rate .02`: successfully loaded locally generated checkpoints and produced value, scenario P&L, physical-unit sensitivities and instrument attribution. These are approximate surrogate values, not newly computed MC references.

## Boundaries and reproducibility

Original reference materials, notebook 01 and `results/milestone1/` were preserved. `docs/milestone1_README.md` archives the original README. Code/configuration hashes are saved in `results/final/code_manifest.json`; dependencies, seed roles, actual costs and config hash are saved separately.

Larger and Figure-3-budget configurations were not executed. Coupon memory and discrete KI were payoff-tested, not independent learning sweeps. Seasoned notes, continuous barriers, local/stochastic volatility, market calibration, gamma/cross-Greek validation and dynamic hedging are deferred. Autocall LR-trained results remain experimental even after the local numerical checks. No remote publication is part of this validation.
