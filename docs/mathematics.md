# Milestone 1: mathematical purpose and conventions

## 1. A model with an exact reference

Let `d` asset forwards follow `dF = diag(sigma) dW`, where the Brownian correlation matrix is `rho`. Annual covariance is `Sigma = diag(sigma) rho diag(sigma)`. The implementation uses years for time and absolute normal volatility in asset units per square root year. Forwards can be negative.

For one remaining horizon `tau`, the exact conditional terminal law is

\[
F_T\mid F_t=f=f+\sqrt{\tau}LZ,\quad Z\sim N(0,I_d),\quad LL^\top=\Sigma.
\]

**Purpose:** provide an independently checkable simulator without Euler time-step bias. `simulate_terminal` draws this terminal distribution. It does not simulate an entire time grid; a terminal sample is sufficient for European basket payoffs. A later path-dependent instrument would need a path simulator.

`BachelierBasket` checks finite inputs, dimensions, nonnegative volatility, symmetric unit-diagonal correlation and positive semidefiniteness. An eigen-root handles rank deficiency; only roundoff-scale negative eigenvalues are clipped. Row samples use `Z @ L.T`. Inputs may have signed or unnormalized weights, although our seven-asset configuration uses positive weights summing to one.

These are driftless **forwards**, not spot prices with an omitted nonzero risk-neutral drift. At zero rates they can be interpreted as driftless asset levels, matching the paper's idealized basket setting. An externally supplied positive discount factor `D` discounts the payoff only. Holding initial forwards fixed while changing `D` does not change the simulated terminal mean.

## 2. The payoff and analytical benchmark

For a European basket call,

\[
Y=(w^\top F_T-K)^+.
\]

**Purpose:** turn a terminal asset vector into an unbiased, noisy sample of the option's undiscounted conditional value. `basket_payoff` implements this payoff (and its put counterpart). It is not yet a training-data generator: sampled training states and pathwise derivatives come in milestone 2.

The basket is Gaussian with mean `b = w^T f` and standard deviation `s = sqrt(tau) ||L^T w||`. Therefore, for `s > 0`,

\[
C=D[(b-K)\Phi(d)+s\phi(d)],\quad
P=D[(K-b)\Phi(-d)+s\phi(d)],\quad d=\frac{b-K}{s}.
\]

**Purpose:** exact ground truth for price errors. `bachelier_price` evaluates the scalar normal formula with array broadcasting; `basket_price` first projects multi-asset states onto the basket. The same model works in one or seven assets. The `s = 0` branch returns discounted intrinsic value and avoids division by zero. `C - P = D(b-K)` provides a deterministic identity check. Gaussian numerical quadrature in tests gives an oracle independent of our formula implementation.

The benchmark is one dimensional in basket value even though each state has seven inputs. This property will later test whether a network learns the relevant direction; no learning claim is made in milestone 1.

## 3. Monte Carlo mean and uncertainty

For iid discounted payoffs `V_i = D Y_i`,

\[
\widehat C=\frac1N\sum_iV_i,\quad
\widehat{\operatorname{SE}}(\widehat C)=
\sqrt{\frac{\sum_i(V_i-\bar V)^2}{N(N-1)}}.
\]

**Purpose:** validate the distribution and payoff pipeline against exact prices while quantifying expected sampling error. `monte_carlo_price` combines batch means and centered sum of squares with the parallel variance identity, avoiding the cancellation in `E[V^2]-E[V]^2` and storing only one batch. Sample count must be at least two.

A nominal 95% interval is `mean +/- Phi^{-1}(0.975) SE`, justified asymptotically by the CLT. It is not a finite-sample guarantee. An all-zero sample can miss a rare positive payoff, leaving zero empirical SE; the analytical price remains the reference. Antithetic paths are intentionally absent because treating correlated pairs as iid would give incorrect standard errors.

For independent repeated simulations at a fixed state,

\[
\operatorname{RMSE}_N=\sqrt{R^{-1}\sum_{r=1}^R(\widehat C_{N,r}-C)^2}.
\]

For independent test states, the same formula averages errors over states instead of repeats. These are distinct populations and are saved separately. The theoretical MC error scale is proportional to `N^{-1/2}`; a finite set of 16 repeats does not guarantee a monotone empirical curve. Confidence intervals apply to individual price estimates, not to the reported RMSE curve.

## 4. Seeds, timing and forthcoming Greeks

`numpy.random.Generator` is caller-owned. No simulator changes NumPy's global RNG. The benchmark uses distinct seed roots for test states, state-level conditional simulations and repeated convergence runs; `SeedSequence.spawn` supplies per-state/per-run children. Version and platform metadata are saved because floating-point linear algebra and eigenvector signs may differ across environments.

MC timing includes random numbers, terminal matrix multiplication, payoffs and moment reduction; analytical timing covers one vectorized call over all test states. These are measured wall times without a warm-up protocol and are not a speed comparison between neural-network training methods. File writes and plotting are excluded. Factorization occurs once when the model is constructed and is excluded from both pricing timings.

Milestone 2 will derive expected deltas and almost-sure pathwise derivatives, specify the payoff-kink convention, validate PyTorch autograd with fixed exogenous shocks, and then test the expectation of derivative labels against analytical Greeks. Finite differences and autograd are deliberately absent from this milestone.
