"""Integer token charges for inference attempts. No client, benchmark or billing dependencies."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from types import MappingProxyType

PRICING_VERSION = "siliconflow-inspired-v1"
DEFAULT_COEFFICIENTS = MappingProxyType(
    {"Qwen3-4B": (36, 26), "Qwen3-8B": (60, 60), "Qwen3-32B": (140, 570)}
)


def _count(value):
    # In particular, bool is a subclass of int but is not a valid token count.
    return value if type(value) is int and value >= 0 else None


def _canonical(model: str) -> str | None:
    name = model.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
    return next((key for key in DEFAULT_COEFFICIENTS if key.casefold() == name.casefold()), None)


@dataclass(frozen=True)
class CostModel:
    model: str
    input_coefficient: int
    output_coefficient: int

    def __post_init__(self):
        if not self.model.strip():
            raise ValueError("A cost model name is required")
        if _count(self.input_coefficient) is None or _count(self.output_coefficient) is None:
            raise ValueError("Cost coefficients must be nonnegative integers")

    @classmethod
    def resolve(
        cls,
        served_model: str,
        *,
        cost_model: str | None = None,
        coefficients: tuple[int, int] | None = None,
    ) -> CostModel:
        """Resolve exact model names or explicitly identify a server alias. Never guess a rate."""
        name = served_model if cost_model is None else cost_model
        canonical = _canonical(name)
        known = _canonical(served_model)
        if known and known != canonical:
            raise ValueError(f"Cost model {name!r} conflicts with served model {served_model!r}")
        if coefficients is None:
            if not canonical:
                raise ValueError(
                    f"No coefficients for {name!r}. Supply --cost-model or --cost-coefficients"
                )
            coefficients = DEFAULT_COEFFICIENTS[canonical]
        return cls(canonical or name, *coefficients)

    def account(self, *, input_tokens, output_tokens, latency_seconds) -> dict:
        """Record one attempt. Input tokens include any cached subset exactly once."""
        inputs, outputs = _count(input_tokens), _count(output_tokens)
        missing = inputs is None or outputs is None
        known = 0
        if inputs is not None:
            known += inputs * self.input_coefficient
        if outputs is not None:
            known += outputs * self.output_coefficient
        if (
            type(latency_seconds) not in (float, int)
            or not math.isfinite(latency_seconds)
            or latency_seconds < 0
        ):
            latency_seconds = None
        return dict(
            **asdict(self),
            input_tokens=inputs,
            output_tokens=outputs,
            latency_seconds=latency_seconds,
            missing_usage=missing,
            known_cost=known,
            normalized_cost=None if missing else known,
        )


def _totals(calls):
    totals = {"call_count": len(calls)}
    for metric in ("input_tokens", "output_tokens", "latency_seconds", "normalized_cost"):
        values = [c[metric] for c in calls if c[metric] is not None]
        missing = len(calls) - len(values)
        # A partially reported attempt contributes every available component to the known subtotal.
        known = sum(c["known_cost"] for c in calls) if metric == "normalized_cost" else sum(values)
        totals[metric] = dict(
            known_sum=known, missing_attempts=missing, total=None if missing else known
        )
    return totals


def summarize(calls: Iterable[dict]) -> dict:
    """Reduce one account() record per attempt, across arbitrary numbers of models."""
    calls = list(calls)
    groups = defaultdict(list)
    for call in calls:
        groups[call["model"]].append(call)
    by_model = {}
    for name, group in groups.items():
        rates = {(c["input_coefficient"], c["output_coefficient"]) for c in group}
        if len(rates) != 1:
            raise ValueError(f"Conflicting cost coefficients for {name}")
        inputs, outputs = rates.pop()
        by_model[name] = dict(input_coefficient=inputs, output_coefficient=outputs, **_totals(group))
    return dict(**_totals(calls), by_model=by_model)
