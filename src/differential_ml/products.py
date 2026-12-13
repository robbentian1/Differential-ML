"""Precisely specified cash-settled products; cashflows exclude initial premium."""

from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class European:
    kind: str = "vanilla"
    option: str = "call"
    strike: float = 100.0
    maturity: float = 1.0
    asset: int = 0
    weights: tuple = ()
    references: tuple = ()

    def __post_init__(self):
        if self.kind not in ("vanilla", "arithmetic", "geometric", "worst"):
            raise ValueError("unknown product")
        if self.option not in ("call", "put") or self.strike <= 0 or self.maturity <= 0:
            raise ValueError("positive strike/maturity and call/put required")
        if not np.isfinite([self.strike, self.maturity]).all():
            raise ValueError("finite strike and maturity required")
        if not isinstance(self.asset, int) or self.asset < 0:
            raise ValueError("asset index must be a nonnegative integer")
        if self.kind in ("arithmetic", "geometric"):
            w = np.asarray(self.weights)
            if w.ndim != 1 or len(w) == 0 or np.any(w < 0) or not np.isclose(w.sum(), 1):
                raise ValueError("basket weights must be nonnegative and sum to one")
        if self.kind == "worst" and (
            not self.references
            or not np.isfinite(self.references).all()
            or min(self.references) <= 0
        ):
            raise ValueError("positive initial references required")

    @property
    def times(self):
        return (self.maturity,)

    def cashflows(self, paths):
        if paths.ndim != 3 or paths.shape[1] != 1:
            raise ValueError("European payoff requires one terminal observation")
        dimension = paths.shape[-1]
        if self.kind == "vanilla" and self.asset >= dimension:
            raise ValueError("asset index outside the simulated asset vector")
        if self.kind in ("arithmetic", "geometric") and len(self.weights) != dimension:
            raise ValueError("one basket weight required for each asset")
        if self.kind == "worst" and len(self.references) != dimension:
            raise ValueError("one reference level required for each asset")
        terminal = paths[:, -1, :]
        if self.kind == "vanilla":
            level = terminal[:, self.asset]
        elif self.kind == "arithmetic":
            level = terminal @ torch.tensor(self.weights, dtype=paths.dtype)
        elif self.kind == "geometric":
            level = torch.exp(terminal.log() @ torch.tensor(self.weights, dtype=paths.dtype))
        else:
            # Worst-of strike is normalized performance, typically 1.0, not 100.
            level = (terminal / torch.tensor(self.references, dtype=paths.dtype)).min(dim=1).values
        sign = 1 if self.option == "call" else -1
        return torch.clamp(sign * (level - self.strike), min=0)[:, None]


@dataclass(frozen=True)
class Autocallable:
    """Newly issued note. Coupons first, then autocall, then maturity principal.

    Autocall only at nonfinal dates. Coupon accrual = annual rate * date spacing.
    A missed coupon is unpaid unless memory=True and a later coupon qualifies.
    At maturity: if knock-in and worst<1, principal participates 1:1 in downside;
    otherwise principal repays at par. Knock-in is terminal-only or discrete at
    contractual observation dates; it is NEVER interpreted as continuous monitoring.
    """

    references: tuple = (100.0, 100.0, 100.0)
    times: tuple = (0.25, 0.5, 0.75, 1.0)
    notional: float = 100.0
    autocall_barrier: float = 1.0
    coupon_barrier: float = 0.7
    coupon_rate: float = 0.08
    knock_in_barrier: float = 0.6
    memory: bool = False
    knock_in: str = "terminal"

    def __post_init__(self):
        values = [
            *self.references,
            *self.times,
            self.notional,
            self.autocall_barrier,
            self.coupon_barrier,
            self.coupon_rate,
            self.knock_in_barrier,
        ]
        if not np.isfinite(values).all() or min(self.references, default=0) <= 0:
            raise ValueError("finite parameters and positive references required")
        if (
            not self.times
            or np.any(np.diff(np.r_[0, self.times]) <= 0)
            or min(self.notional, self.autocall_barrier, self.coupon_barrier, self.knock_in_barrier)
            <= 0
            or self.coupon_rate < 0
        ):
            raise ValueError("invalid dates, barriers or notional")
        if self.knock_in not in ("terminal", "discrete"):
            raise ValueError("knock_in must be terminal or discrete")

    def cashflows(self, paths):
        if paths.shape[1:] != (len(self.times), len(self.references)):
            raise ValueError("autocallable path dimensions mismatch")
        worst = (paths / torch.tensor(self.references, dtype=paths.dtype)).min(dim=2).values
        alive = torch.ones(len(paths), dtype=torch.bool)
        memory = torch.zeros(len(paths), dtype=paths.dtype)
        hit = torch.zeros(len(paths), dtype=torch.bool)
        flows = []
        for j, dt in enumerate(np.diff(np.r_[0, self.times])):
            hit = hit | (worst[:, j] < self.knock_in_barrier)
            due = memory + self.notional * self.coupon_rate * dt
            qualifies = worst[:, j] >= self.coupon_barrier
            coupon = torch.where(alive & qualifies, due, 0.0)
            memory = torch.where(qualifies, 0.0, due) if self.memory else torch.zeros_like(due)
            if j < len(self.times) - 1:
                called = alive & (worst[:, j] >= self.autocall_barrier)
                flows.append(coupon + called.to(paths.dtype) * self.notional)
                alive = alive & ~called
            else:
                knocked = (
                    hit if self.knock_in == "discrete" else worst[:, j] < self.knock_in_barrier
                )
                redemption = self.notional * torch.where(
                    knocked, torch.minimum(worst[:, j], torch.ones_like(worst[:, j])), 1.0
                )
                flows.append(coupon + alive.to(paths.dtype) * redemption)
        return torch.stack(flows, dim=1)
