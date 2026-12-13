# Methodology and mathematical conventions

## The research question

Does training on both values and input sensitivities improve pricing accuracy, Greek accuracy, sample efficiency and portfolio scenario analysis relative to training on values alone?

This project uses **Differential Machine Learning** in the sense of Huge and Savine (2020). It is unrelated to double/debiased machine learning for causal inference.

Four different objects must be kept separate:

1. **Financial model:** risk-neutral Bachelier or GBM dynamics specify a conditional distribution of future states and discounted cash flows. They determine the model price. A neural network does not replace those assumptions with a return forecast.
2. **Ordinary supervised learning:** fit a function to input/value labels. Here values are discounted simulated payoffs averaged over a small number of paths, rather than observed market prices.
3. **Differential training:** fit values and an unbiased estimate of their conditional price gradient. It supplies information about the shape of the price function and incurs extra differentiation cost.
4. **Automatic differentiation at inference:** differentiate a trained network to obtain its input sensitivities. This is possible for BOTH networks. It does not make a value-only network differentially trained or guarantee accurate Greeks.

## Models, simulation and units

The original seven-asset Bachelier benchmark remains unchanged in `configs/milestone1.json` and notebook 01. Its exact terminal distribution and arithmetic basket price are documented in `mathematics.md`. Its weights and covariance are independent fixed project choices. A new learning experiment uses the same model, strike 110, one-year remaining maturity and those same parameters. The laptop sweep is not a numerical reproduction of the original Figure 3 training budget. `configs/figure3.json` supplies the 1,024/65,536 training-size and 1,024 test-state design for a larger optional run; its Adam/cosine schedule and fixed covariance still differ from the authors' setup.

The positive-price model is correlated risk-neutral GBM:

\[
dS_i/S_i=(r-q_i)dt+v a_i dW_i,\qquad dW_i dW_j=\rho_{ij}dt.
\]

`x = (S_1,...,S_d,v,r)` contains absolute spots, a shared volatility level and a continuously compounded rate. Asset volatility is `sigma_i = v*a_i`; `a_i` is a fixed positive relative volatility. The experiments use all `a_i=1`, continuous dividend yield `q_i=0.01`, and equicorrelation 0.35. Correlation is checked for symmetry, unit diagonal and positive definiteness; Cholesky generates correlated standardized shocks. Singular correlation is supported in the preserved Bachelier code, but rejected in GBM because the likelihood-ratio density scores require an inverse covariance.

With observation spacing `dt_k`, simulation is exact at each contractual date:

\[
S_{i,k}=S_{i,k-1}\exp\{(r-q_i-\tfrac12\sigma_i^2)dt_k+\sigma_i\sqrt{dt_k}z_{i,k}\}.
\]

There is no Euler error and no inference of continuous barrier crossings between observations. A cash flow `H_k` settles immediately at `t_k` and contributes `exp(-r*t_k)*H_k`. There is no credit spread, default, funding adjustment, stochastic volatility or volatility smile.

Time is in years; spots and option cash flows use a generic common currency. Volatility/rate inputs are decimals: 0.25 means 25% volatility. Delta is price per spot unit. Vega is derivative per **1.0** absolute volatility: multiply by 0.01 for one volatility percentage point. Rho is derivative per **1.0** rate: multiply by 0.0001 for one basis point. Shared vega changes all asset volatilities with their fixed relative loadings; it is not a vector of separately calibrated volatilities.

Vanilla calls/puts use Black-Scholes with continuous dividends. The geometric basket has a normal log: mean log is `sum_i w_i log(S_i) + [r-sum_i w_i q_i - 0.5 sum_i w_i sigma_i^2]T`, variance is `T*w' diag(sigma) rho diag(sigma) w`. Integrating its lognormal payoff supplies an exact price; differentiating that formula supplies reference Greeks, validated against Monte Carlo. Arithmetic baskets and worst-of Europeans generally use MC references. Worst-of Europeans act on `min_i(S_i/reference_i)` with normalized strike 1, whereas arithmetic/geometric basket strikes are in spot units (100). Do not confuse their units; the book's explicit multiplier 100 converts the worst-of unit payoff to currency-scale exposure.

## Labels: when differentiation is valid

The training target is the mean of **8 conditional discounted path payoffs per market state** in the laptop GBM configuration, with gradients averaged over the same paths. These remain noisy MC estimates. The Bachelier learning benchmark uses one path per state to retain the original noisy-payoff training setting.

European vanilla, basket and worst-of payoffs are continuous and almost surely differentiable (strike kinks and worst-underlying ties have probability zero in a nonsingular GBM). Their pathwise derivatives are integrable, allowing differentiation and expectation to commute. `torch.autograd.grad(sum(payoffs), inputs)` computes independent path gradients with fixed exogenous normal shocks. Fixed-noise finite differences, Black-Scholes and geometric-basket Greeks provide separate checks. This claim does not extend to differentiating barrier indicators.

The autocallable has discontinuous coupon, call and knock-in events. Naive pathwise differentiation is explicitly rejected. We use a **likelihood-ratio (LR) estimator** for the exact unsmoothed discrete-observation contract. For density `p_theta` and a payoff that depends on parameters through the simulated states, differentiation of the integral gives `E[H*d log(p_theta)/d theta]`, plus explicit derivatives such as discounting. LR labels are NOT pointwise derivatives of a payoff holding the normal shocks fixed; their conditional expectations estimate price derivatives. Full-rank correlation, positive spots and volatility, finite observation times and integrability are essential assumptions.

For correlated standard shocks `z_k`, let `A_k=rho^{-1} z_k`, `dt_k=t_k-t_{k-1}`, and `sigma_i=v*a_i`. Scores evaluated holding all observed path levels fixed are

\[
U_{S_i}=\frac{A_{1,i}}{S_i\sigma_i\sqrt{dt_1}},\quad
U_{v,k}=\frac{z_k^T\rho^{-1}z_k-d}{v}-\sqrt{dt_k}\sum_i a_i A_{k,i},\quad
U_{r,k}=\sqrt{dt_k}\sum_i A_{k,i}/\sigma_i.
\]

For cash flow `H_j`, use cumulative vega/rate scores only through payment `t_j`. Spot uses the first transition score. The rate estimate includes **minus `t_j` times discounted cash flow**, from differentiating discounting. A deterministic control variate puts notional `N` at the final date: replace `H_j` by `H_j-N*1(j=m)` in the score product only. Its expected score is zero, so it reduces variance without changing the derivative; explicit discount derivatives still use the original cash flows.

`greek_validation.csv` compares LR against central common-random-number differences at five ordinary/stressed/near-barrier states and two bump sizes, using paired difference standard errors. The finite-difference reference has finite-bump bias and sampling error. Passing these checks supports the implementation under the stated model; it does not establish uniformly precise autocall Greeks. Autocallable differential-learning results remain **experimental**, with LR reference noise reported separately.

## Differential loss, scaling and fair comparisons

A shared train-only transformation uses `z=(x-mu_x)/s_x`, `u=(y-mu_y)/s_y`. Chain rule requires the derivative target

\[
\partial u/\partial z_j=(s_{x,j}/s_y)\partial y/\partial x_j.
\]

The loss is

\[
L=[MSE(\widehat u,u)+\lambda\,d^{-1}\sum_j MSE((\partial_j\widehat u-g_{z,j})/RMS(g_{z,j}))]/(1+\lambda).
\]

The derivative RMS floor is 0.05, and `lambda=1` is fixed in the configuration before evaluation. Value-only training uses `lambda=0`. Inputs, outputs and derivative RMS are computed only on the selected training prefix. Validation and test information do not enter scaling. Smooth Softplus activations permit differentiable input gradients; `create_graph=True` keeps their sensitivity loss connected to network parameters.

The paired networks have three hidden layers of 32 units, identical initialization/minibatch orders for a seed, Adam, a cosine learning-rate schedule, the same fixed 100-epoch budget and a common **validation price MSE** checkpoint rule. Equal epochs are not equal wall-clock time: differentiated training does more work, which is recorded. The quadratic ridge baseline supplies a lower-cost comparison. Saved checkpoints are local artifacts produced by this run; never load arbitrary untrusted PyTorch pickle files.

## Splits, reference uncertainty and cost

State/shock seed roles are recorded in `seed_manifest.json`. Training sizes are nested prefixes within a seed; data are matched across methods. Seeds 11 and 29 generate separate training and validation states. Each product has common held-out test states across methods/seeds, with different independent reference shocks. Exact row-overlap checks supplement the seed separation. State sampling is an experimental design distribution, not a forecast of future returns.

Each GBM case has 24 ordinary, 24 stress and 24 boundary-focused states. Boundary sampling concentrates one asset around 0.6/0.7/1.0 for the autocallable, and spots around 100 for Europeans. Stress includes simultaneous up/down spots, volatility up to 50%, and rates outside the core range. A boundary STATE is not the same as a realized future barrier crossing. The Bachelier case uses 128 independent Gaussian states without GBM region labels. Arithmetic baskets in 1, 3 and 7 dimensions provide an independent dimension study; test draws are different across dimensions and the basket distribution changes with diversification, so this is not a controlled causal estimate of dimension alone.

BS and geometric-basket references are analytical. Other test states use 32,768 paths, storing price/Greek SE for every state. Observed error includes reference noise. The optional `sqrt(max(mean(error^2-SE^2),0))` diagnostic removes estimated independent reference variance in mean-square expectation; clipping and finite samples mean it is not an exact true-error estimate. Seed dispersion over two runs is descriptive, not a confidence interval. Tail errors and regional errors use the same saved test samples.

Timings distinguish value-only and joint label generation, validation labels, model fitting, batched price+Greek inference and reference price+Greek evaluation. A sweep shares its largest generated dataset; per-row label costs therefore describe that **actual max-size dataset**, not a fabricated scaled small-size estimate. The break-even diagnostic includes those labels, validation and fit time, divided by measured per-state time saving. It is a throughput estimate, not a guarantee: analytical pricing may be faster than a network; reference costs include Greeks and Python loops for MC; accelerator, caching and batching choices change results. Complete job and material-build times are recorded separately.

## Portfolio use and limits

For quantities `q_i` and multipliers `m_i`, `P(x)=sum_i q_i*m_i*V_i(x)` and gradients aggregate with the same factors and explicit mappings from each instrument's spot subset to the shared market vector. The book contains long and short vanilla, arithmetic/geometric basket, worst-of and autocallable positions. Instrument attribution, stressed exposures, a proposed additional trade and bounded hedge alternatives are saved. Local P&L uses the base gradient dotted with the shock; full revaluation captures nonlinear effects and barrier-related changes.

Contracts are **newly issued at valuation time**. Instantaneous scenario changes leave their fixed references and contract terms unchanged. Seasoned autocallables would require call-alive state, coupon memory, historical knock-in events and remaining dates; those are not implemented. Cross-instrument prices use independent MC streams to make estimator variances additive; they still share the same economic market factors. Base/scenario paths within an instrument use common random numbers, so scenario P&L SE is paired.

Hedges use reference first-order exposures, fractional positions bounded by +/-250, and stocks with an optional ATM call. The optimization targets delta and common vega, not rho, realized loss, transaction cost or gamma. Costs are reported under explicit illustrative assumptions (5bp of stock notional and 0.01 per option unit), with premium cash requirements separate. Reducing targeted exposures can increase untargeted rate risk. These demonstrations concern pricing/risk approximation, not alpha or return prediction.
