# Contract specification: discrete worst-of autocallable

This contract is an independent academic example under constant-parameter GBM. It is not a reconstruction of the authors' proprietary local-volatility autocallable.

| Term | Default and exact interpretation |
|---|---|
| Initial fixings | Three fixed references `(100,100,100)`; not re-fixed under a market scenario |
| Notional | 100 currency units; initial premium is excluded from future cash flows |
| Observation/settlement | 0.25, 0.50, 0.75, 1.00 years; payments settle immediately on observation date |
| Performance | Worst normalized level `W_j=min_i(S_i(t_j)/reference_i)` |
| Coupon | 8% annual rate times observation accrual spacing; 2 units quarterly at default notional |
| Coupon eligibility | `W_j >= 0.70`; coupon paid only if still alive immediately before observation |
| Memory | Default off. If on, missed accruals are paid at the next eligible coupon observation; otherwise unpaid memory is forfeited at termination |
| Autocall | At the first three dates only, `W_j >= 1.00` redeems notional; eligible coupon is paid FIRST on that same date |
| Terminal principal | If no prior call and no knock-in, repay 100; if knocked in, repay `100*min(1,W_final)` |
| Knock-in default | **Terminal-only:** `W_final < 0.60`; equality does not knock in |
| Knock-in alternative | **Discrete:** at least one contractual observation has `W_j < 0.60`; this is not continuous monitoring |
| Maturity event order | Last eligible coupon, then maturity principal; no separate maturity autocall |
| Discounting | Each cash flow at its own observation date using `exp(-r*t_j)` |
| State scope | New issues only; no seasoned-note pricing from spot/volatility alone |

All barriers are dimensionless normalized performances, not spot prices. There are no rebates, default, issuer spread, settlement lag or dividend cash-flow adjustments beyond GBM's continuous dividend yield. Autocall, coupon and knock-in barriers are configurable positive numbers. If autocall occurs below the coupon barrier, principal redeems without that coupon (or unpaid memory).

## Worked paths

The entries below are successive worst normalized performances. Payments are **undiscounted**; all later payments vanish after an early call.

| Worst performances | Convention | Payments at the four dates | Explanation |
|---|---|---|---|
| 1.05, 0.50, 0.50, 0.50 | Default | 102, 0, 0, 0 | First coupon plus early principal; later levels are irrelevant |
| 0.65, 0.90, 0.90, 0.90 | No memory | 0, 2, 2, 102 | First coupon missed; principal repays at maturity |
| 0.65, 0.90, 0.90, 0.90 | Memory on | 0, 4, 2, 102 | Second coupon includes the missed first accrual |
| 0.50, 0.50, 0.50, 0.50 | Default | 0, 0, 0, 50 | Terminal knock-in with 50% capital loss |
| 0.50, 0.80, 0.80, 0.90 | Terminal KI | 0, 2, 2, 102 | Recovery avoids a terminal-only knock-in |
| 0.50, 0.80, 0.80, 0.90 | Discrete KI | 0, 2, 2, 92 | First observation activates downside participation; final principal 90 |
| 0.60, 0.60, 0.60, 0.60 | Default | 0, 0, 0, 100 | Exact knock-in equality remains protected |

These examples are tested directly. Price/Greeks use independent simulation; the examples are payoff-logic tests, not valuation estimates. Because payments jump at barriers, naive differentiation through the event indicators does not give valid price Greeks. See `methodology.md` for the LR estimator and its numerical checks.
