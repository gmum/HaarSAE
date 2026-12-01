"""The reverse-annealed lambda schedule (§3.4) -- "the schedule is the method".

The Haar weight is decreased linearly from ``lambda_0 = 4`` to ``lambda_T = 0``
over the entire run:

    lambda_t = lambda_0 + t/(T-1) * (lambda_T - lambda_0),   t = 0, ..., T-1.

The key property is the *endpoint*: at ``t = T-1`` the weight is exactly zero,
so the loss reduces to the plain reconstruction objective of a flat top-k SAE.
The hierarchy is paid for entirely in the early high-lambda phase and is then
allowed to remain whatever survives free reconstruction.

Modes implemented:
  * ``reverse`` : lambda_0 -> lambda_T  (the paper's method; defaults 4 -> 0)
  * ``forward`` : lambda_T -> lambda_0  (ablation; the same ramp, run in the opposite
                  temporal order)
  * ``fixed``   : constant lambda_0 (the §4.4 fixed-lambda control, e.g. 3)

``t`` is a *global step* index in ``[0, T)``. ``T`` is the total number of
optimiser steps (epochs * steps_per_epoch).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class LambdaSchedule:
    mode: str = "reverse"  # "reverse" | "forward" | "fixed"
    lambda_0: float = 4.0
    lambda_T: float = 0.0
    total_steps: int = 1

    def __post_init__(self) -> None:
        if self.mode not in ("reverse", "forward", "fixed"):
            raise ValueError(f"unknown schedule mode {self.mode!r}")
        if self.total_steps < 1:
            raise ValueError("total_steps must be >= 1")

    def value(self, step: int) -> float:
        """Lambda at global optimiser step ``t = step`` (clamped to [0, T-1])."""
        t = max(0, min(step, self.total_steps - 1))
        if self.mode == "fixed":
            return float(self.lambda_0)
        # Linear interpolation across [0, T-1]. With T == 1 there is a single
        # step and we return the starting value of the chosen direction.
        if self.total_steps == 1:
            frac = 0.0
        else:
            frac = t / (self.total_steps - 1)
        if self.mode == "reverse":
            # lambda_0 -> lambda_T
            return float(self.lambda_0 + frac * (self.lambda_T - self.lambda_0))
        else:  # forward: same ramp, opposite temporal order (lambda_T -> lambda_0)
            return float(self.lambda_T + frac * (self.lambda_0 - self.lambda_T))
