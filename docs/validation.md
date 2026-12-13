# Milestone 1 validation record

Validated locally on 5 December 2026 with Python 3.12.13, macOS arm64, NumPy 2.5.5, SciPy 1.18.1 and PyTorch 2.15.0. The exact installed versions are in `requirements/lock-macos-arm64-py312.txt`; the experiment writes its environment to `results/milestone1/summary.json`.

## Numerical checks

- `python -m pytest -q`: **49 passed**.
- Analytical prices checked against the known ATM expression, independent Gaussian quadrature, put-call parity and deterministic boundary cases.
- Simulation checked for mean/covariance, singular correlation and seeded reproducibility.
- Monte Carlo checked against analytical prices using six estimated standard errors as the regression tolerance, and streaming moments compared with direct sample moments.
- No derivative-label, autograd, Greek or neural-network accuracy claim is included in this milestone.

## Experiment and reproducibility

- Both the notebook and `scripts/run_milestone1.py` executed successfully. A separate CLI output directory reproduced the saved seeded base price, test-state price RMSE and per-size convergence RMSE.
- Base analytical price: **1.733761434334824** asset units.
- Price RMSE across 32 independent test states at 16,384 conditional MC paths per state: **0.04486640758240693** asset units.
- MC convergence uses 16 independent repeats per path count, with detailed errors and standard errors in `convergence_repeats.csv`. These are independent project results, not published paper results or a Figure 3 learning reproduction.
- Timings are measured and stored with each execution. They vary between runs and were not used as pass/fail thresholds.

## Environment and packaging

- PyTorch imported and performed a float64 CPU tensor smoke check. Automatic differentiation is intentionally deferred to milestone 2.
- `python -m pip check`: no broken requirements.
- Ruff lint and formatting checks passed for source, scripts and tests.
- `python -m build --no-isolation`: source distribution and wheel built successfully.
- A GitHub Actions workflow is supplied, but no hosted CI run has occurred and no changes have been pushed to GitHub.

## Notebook and visual inspection

The notebook executed all seven code cells top-to-bottom in a fresh Jupyter kernel, saved its outputs and passed nbformat validation. Saved text/table outputs were checked against `summary.json`. The generated PNG was visually inspected: both panels, labels, legends and uncertainty marks were visible without clipping.

An HTML preview was exported locally. Full notebook browser inspection was unavailable because the browser security policy blocks local `file:` URLs. No full browser-layout verification is claimed. To inspect locally after setup, run `python -m jupyterlab notebooks/01_bachelier_benchmarks.ipynb` and review the saved notebook. This limitation does not affect the completed kernel execution or the numerical tests.
