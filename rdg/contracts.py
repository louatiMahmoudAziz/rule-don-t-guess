"""Resource limits are integers. Costs are in reference microdollars and tokens."""

from __future__ import annotations
from dataclasses import dataclass
from math import isfinite


def _integer(n, minimum=0):
    if type(n) is not int or n < minimum:
        raise ValueError(f"Expected an integer >= {minimum}, got {n!r}")


@dataclass(frozen=True, slots=True)
class Cost:
    tokens: int = 0
    micros: int = 0
    calls: int = 0

    def __post_init__(self):
        for n in (self.tokens, self.micros, self.calls):
            _integer(n)

    def __add__(self, other):
        return Cost(self.tokens + other.tokens, self.micros + other.micros, self.calls + other.calls)

    def __mul__(self, count):
        return Cost(self.tokens * count, self.micros * count, self.calls * count)

    def within(self, bound):
        return self.tokens <= bound.tokens and self.micros <= bound.micros and self.calls <= bound.calls


@dataclass(frozen=True)
class Contract:
    verifications: int
    batch: int = 1
    classify_batch: int = 32
    level: str = "I1"
    fallback: bool = False
    # None permits a best-effort result. A numeric target requires a current estimate.
    max_residual: float | None = None
    max_tokens: int | None = None
    max_micros: int | None = None
    max_calls: int | None = None
    max_steps: int | None = None
    seconds: float | None = None
    joint_cap: int = 1296
    samples: int = 64
    fix_rate: float | None = None
    break_rate: float | None = None
    seed: int = 0

    def __post_init__(self):
        _integer(self.verifications)
        if type(self.fallback) is not bool or type(self.seed) is not int:
            raise ValueError("Expected a boolean fallback and integer seed")
        for n in (self.batch, self.classify_batch, self.joint_cap, self.samples):
            _integer(n, 1)
        for n in (self.max_tokens, self.max_micros, self.max_calls, self.max_steps):
            if n is not None:
                _integer(n)
        for n in (self.seconds, self.max_residual):
            if n is not None and (n < 0 or not isfinite(n)):
                raise ValueError("Expected a finite nonnegative limit")
        if self.level not in ("I0", "I1", "I2", "I3", "I4"):
            raise ValueError("Unknown estimator")
        if self.level == "I3" and any(
            v is None or not 0 <= v <= 1 for v in (self.fix_rate, self.break_rate)
        ):
            raise ValueError("I3 requires empirical fix and break probabilities")

    def violation(self, cost: Cost, steps: int, elapsed: float) -> str:
        for name, usage, limit in (
            ("tokens", cost.tokens, self.max_tokens),
            ("reference cost", cost.micros, self.max_micros),
            ("calls", cost.calls, self.max_calls),
            ("steps", steps, self.max_steps),
        ):
            if limit is not None and usage > limit:
                return f"{name} limit"
        if self.seconds is not None and elapsed >= self.seconds:
            return "deadline"
        return ""
