# Scope audit and completion map

## Starting point, verified 12 December 2026

The workspace initially contained only the completed first milestone: five Bachelier pricing/simulation/benchmark modules, one executed notebook, 49 tests, one seven-asset configuration, generated MC-validation outputs and mathematical/source/roadmap documents. It contained no neural networks, label generators, GBM products, autocallables or portfolio tool. No AGENTS.md instructions were found in the workspace/parent project tree. No additional reference PDFs or implementation notebooks were present beyond the original benchmark and cited links.

Reusable components were the installable src layout, NumPy/SciPy environment, validated Bachelier terminal law, analytical basket price, stable MC moments, explicit RNG conventions, experiment provenance and clean-kernel notebook runner. All original reference materials and milestone-1 outputs remain in place. The original README is preserved as `milestone1_README.md`; the historical roadmap/validation continue to describe that milestone, not current overall completion.

## Implementation stages completed

1. Added exact correlated GBM, BS prices/first Greeks, geometric benchmark, arithmetic/worst-of Europeans and a specified discrete autocallable; validated these before training.
2. Added smooth-payoff autograd labels, LR note labels, paired CRN estimator checks, train-only normalization, matched value-only/differential MLPs and quadratic baseline; verified gradient-loss backpropagation.
3. Ran the fixed laptop experiment: eight cases, two sample sizes and two seeds, independent references, ordinary/stress/boundary regions, saved labels/checkpoints/curves/errors and measured costs.
4. Ran mixed-book scenarios, attribution, changed exposures, proposed-trade and constrained first-order hedge demonstrations; completed focused differential PCA/regression checks; generated report, figures and end-to-end teaching notebook.

## What is demonstrated versus configured

| Capability | Status |
|---|---|
| Vanilla BS call/put pricing and first Greeks | Implemented, mathematical tests and MC/AD checks; main learning sweep uses calls |
| Bachelier seven-asset benchmark | Original preserved; independent learning study executed |
| Arithmetic baskets, 1/3/7 assets | Implemented and learning experiments executed |
| Geometric basket | Analytical/MC validation and learning experiment executed |
| Worst-of European | Implemented; put learning experiment executed; pricing API supports call/put |
| Default autocallable | Pricing, payoff examples, LR/CRN validation and experimental learning executed |
| Memory/discrete KI | Implemented and payoff-tested; not a separate training sweep |
| Mixed book and scenarios | Working reference/surrogate workflow with uncertainties and saved attribution |
| Proposed trade/hedges | Illustrative static demonstration; reference first-order risk, explicit costs/constraints |
| Differential PCA/regression | Implemented, tested, and checked on Bachelier data |
| Large/figure3 configurations | Provided, not executed; no results claimed |
| GitHub publication/hosted CI | Workflow supplied; not run remotely and no push made |

## Deliberately deferred

Seasoned autocallables require historical state (alive/called, coupon memory, knock-in history and remaining dates), which is not represented. Other deferred items are continuous barrier products, Asian options, stochastic/local volatility, market calibration, issuer/default/funding risk, cross-contract conditional neural networks, gamma/cross-Greek validation, dynamic hedge backtesting and real-market return/alpha claims. The additional complexity would require new mathematical and numerical validation; scaffolding many unvalidated products would weaken the research prototype.

## Important limits

Differential training does not dominate every Greek in every case. Two seeds and a small synthetic test grid are descriptive evidence only. Autocall LR labels remain noisy and differential results experimental even after local estimator checks. Model error against a simulated reference includes reference noise. Portfolio results are hypothetical instantaneous new-issue revaluations, not forecasting or investment advice. Runtime/break-even estimates depend on hardware, batching and reference method. No unexecuted larger study is presented as demonstrated evidence.
