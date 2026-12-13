# Class presentation outline

Target: 12-15 minutes plus questions. Use the PDF report and generated figures; inspect the saved result tables before presenting. All numeric claims refer to the independent laptop run, not the original paper.

## 1. Question and motivation (1 minute)

- Can derivative labels make a pricing surrogate accurate with fewer market states?
- Price accuracy alone is insufficient when the approximation is used for portfolio risk.
- State the four comparisons: price, first Greeks, sample efficiency and scenario P&L.
- Clarify: not double/debiased ML and not a return/alpha prediction system.

## 2. Four objects that are easy to confuse (1 minute)

- Risk-neutral model defines price as an expected discounted payoff.
- Value-only learning approximates that expectation from noisy labels.
- Differential training adds unbiased conditional gradient estimates.
- Inference-time autograd differentiates either trained network; it does not certify Greek accuracy.

## 3. Establish trust with vanilla and Bachelier benchmarks (1 minute)

- Show a BS price/Greek check in notebook 02, then the preserved Bachelier setup in notebook 01.
- Exact geometric-basket reference adds a multi-asset check.
- Explain exact GBM transitions, dividends, discounting and parameter units.
- Distinguish our fixed realization from an exact historical Figure 3 image reproduction.

## 4. Payoff logic before machine learning (1 minute)

- Specify the worst-of autocallable with the contract table.
- Walk through 102 early redemption; missed coupon with/without memory; 50 capital-loss redemption.
- Explain coupon-before-call ordering and terminal versus discrete KI.
- Contracts are new issues; seasoned notes need historical state.

## 5. Why naive barrier autograd fails (1-2 minutes)

- Indicator derivatives miss the movement of probability mass across event boundaries.
- Continuous European payoffs use valid pathwise/autograd labels.
- The note uses likelihood-ratio density scores, including explicit discount derivatives.
- Show LR/CRN agreement at two bump sizes and paired SE; emphasize remaining variance and experimental status.

## 6. Differential training mechanics (1 minute)

- Draw the network and its input-gradient branch.
- Present `du/dz = (dy/dx)*scale_x/scale_y`.
- Explain train-only scaling, derivative RMS, fixed loss weight and `create_graph=True`.
- Matched capacity, batches, epochs and independent validation checkpoint criterion; cost is measured rather than assumed equal.

## 7. Sample efficiency (1-2 minutes)

- Show `results/final/figures/sample_efficiency.png`.
- Two sizes, two seeds; explain bands as one seed SD, not a confidence interval.
- Compare matched methods and the quadratic baseline.
- Treat the 1/3/7-asset basket study as robustness with diversification changes, not a pure dimension causal experiment.

## 8. Greek accuracy and negative results (1 minute)

- Show `accuracy_ratios.png`: below one favors differential.
- State price/delta results and the seven-asset GBM vega counterexample.
- Point to stress, boundary, tail and uncertainty tables.
- A first-order training loss does not guarantee gamma/cross-Greeks.

## 9. Mixed-book risk demonstration (2 minutes)

- Show long/short quantities and the worst-of multiplier 100.
- Use `portfolio_scenarios.png` to contrast local P&L and full revaluation.
- Walk through a combined equity/vol/rate shock, with paired MC reference SE and surrogate error.
- Edit the notebook scenario cell or run `scripts/scenario.py` with a new input.
- Show changed exposures and one proposed trade.

## 10. Hedging without overstating the claim (1 minute)

- Compare stocks-only versus stocks plus an ATM call.
- Fractional +/-250 bounds; delta/vega objective; illustrative costs and premium cash separate.
- Show untargeted rho can worsen even when the targeted risk norm falls.
- No realized returns or dynamic hedging backtest is claimed.

## 11. Runtime and focused optional methods (1 minute)

- Account for labels, validation, fit, inference and reference work, not inference alone.
- Analytical references may be cheaper than neural inference; MC amortization depends on use count and implementation.
- Show differential PCA's one relevant Bachelier direction and the saved differential regression comparison.

## 12. Conclusion, limitations and reproducibility (1 minute)

- Answer the research question only for the tested models and finite budgets.
- List two seeds, synthetic states, LR variance, reference noise and stress/extrapolation limits.
- Explain why seasoned notes, stochastic volatility and continuous barriers were deferred.
- End with setup/reproduction commands, saved seeds, tests and report; do not claim an unrun large study or hosted CI result.

## Questions to prepare for

1. Why can noisy derivative labels still help? Their conditional means target the price gradient; extra shape information can outweigh extra noise in finite data, but not always.
2. Is the LR label literally a derivative of a simulated path payoff? No. It is a density-score estimator with the correct conditional gradient expectation.
3. Are test-set price errors entirely network errors? Not with MC references; their SE is saved and reported separately.
4. Why not use BS directly? This benchmark validates the method; amortization is relevant to expensive products, not an argument to replace a cheap exact formula.
5. Does zero residual delta/vega mean a riskless hedge? No: rate risk, nonlinear risk, calibration/model risk, transaction costs and future rebalancing remain.
