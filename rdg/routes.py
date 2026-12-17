"""Candidate generation over a read-only view, followed by independent admission."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping, Protocol

from .contracts import Contract, Cost
from .graph import Op
from .impact import Estimate


@dataclass(frozen=True)
class View:
    task: str
    operation: Op
    contract: Contract
    spent: Cost
    verifications: int
    limit: int
    pending: tuple[int, ...]
    confidence: Mapping[int, float]
    scores: Mapping[int, float]
    joint: tuple
    capped: int
    tie: Mapping[int, int]
    # Per-batch upper bounds, indexed by number of records minus one.
    prices: tuple[Cost, ...]


@dataclass(frozen=True)
class Route:
    op: Op
    ids: tuple[int, ...]
    reason: str
    predicted_gain: float = 0.0


@dataclass(frozen=True)
class Plan:
    routes: tuple[Route, ...]
    cost: Cost = Cost()
    error: str = ""


class Generator(Protocol):
    def reserve(self, view: View) -> Cost: ...
    def generate(self, view: View, timeout: float | None) -> Plan: ...


def batches(view: View, order, reason, priorities=None) -> tuple[Route, ...]:
    """Rank exact batches, then smaller alternatives. The selector never edits them."""
    choices = []
    size = min(view.limit, len(order))
    while size:
        ids = tuple(order[:size])
        gain = sum(priorities[i] for i in ids) if priorities else 0.0
        choices.append(Route(view.operation, ids, reason, gain))
        size //= 2
    return tuple(choices)


class Rules:
    """One instance per session. Static freezes all initial verification priorities."""

    def __init__(self, policy="adaptive", *, weight_confidence=True):
        if policy not in {"adaptive", "static", "random", "confidence"}:
            raise ValueError("Unknown route policy")
        self.policy = policy
        self.weight_confidence = weight_confidence
        self._initial = None

    def reserve(self, view):
        return Cost()

    def generate(self, view, timeout=None):
        ids, conf, tie = view.pending, view.confidence, view.tie
        if view.operation == Op.CLASSIFY:
            return Plan(batches(view, ids, "initial classification"))
        if self.policy == "random":
            return Plan(batches(view, sorted(ids, key=tie.get), "seeded random order"))
        if self.policy == "confidence":
            return Plan(batches(view, sorted(ids, key=lambda i: (conf[i], tie[i])), "least confident"))

        weighted = self.weight_confidence and view.contract.level in ("I0", "I1", "I2")
        priority = {i: view.scores[i] * (1 - conf[i] if weighted else 1) for i in ids}
        joint = view.joint
        if self.policy == "static":
            if self._initial is None:
                self._initial = (priority, joint)
            priority, joint = self._initial
        order = sorted(
            (i for i in ids if priority[i] > 0), key=lambda i: (-priority[i], conf[i], tie[i])
        )
        candidates = []
        reason = f"{self.policy} {view.contract.level}"
        if joint:
            # With equal per-record prices a group's priority is its impact per verification.
            eligible = [
                (score / len(group), group, score)
                for group, score in joint
                if all(i in view.scores for i in group)
            ]
            if eligible:
                ratio, group, score = max(eligible)
                if not order or ratio > priority[order[0]]:
                    partial = batches(
                        view, sorted(group, key=lambda i: (conf[i], tie[i])), "partial group refinement"
                    )
                    if len(group) <= view.limit:
                        candidates.append(Route(Op.VERIFY, group, "joint group refinement", score))
                        partial = partial[1:]
                    candidates.extend(partial)
        if view.contract.fallback or (view.capped and view.contract.max_residual is not None):
            rest = sorted((i for i in ids if priority[i] <= 0), key=lambda i: (conf[i], tie[i]))
            order += rest
            reason += " with confidence fallback"
        elif not order and view.contract.max_residual is not None:
            # A label reported as certain can still contribute to a worst-case residual.
            order = sorted(
                (i for i in ids if view.scores[i] > 0), key=lambda i: (-view.scores[i], tie[i])
            )
        candidates.extend(batches(view, order, reason, priority))
        if not candidates:
            candidates.append(Route(Op.FORMAT, (), f"{reason} found no positive priority"))
        return Plan(tuple(candidates))


@dataclass(frozen=True)
class Decision:
    route: Route
    reserved: Cost
    rejection: str = ""
    invalid: bool = False


def select(
    view: View,
    routes: tuple[Route, ...],
    *,
    spent: Cost,
    steps: int,
    elapsed: float,
    estimate: Estimate | None,
    completion: Callable[[int], tuple[Cost, int]],
) -> tuple[Decision, ...]:
    """First admissible route wins. Recompute costs from the executor's tariff."""
    decisions = []
    contract = view.contract
    pending = set(view.pending)
    for route in routes:
        ids = route.ids
        price = Cost()
        why = ""
        invalid = False
        if route.op == Op.FORMAT:
            if ids or view.operation != Op.VERIFY:
                why = "invalid stop"
                invalid = True
            elif contract.max_residual is not None and (
                estimate is None
                or estimate.residual is None
                or estimate.residual > contract.max_residual
            ):
                why = "residual target unmet"
        elif route.op != view.operation or not ids or len(ids) > view.limit:
            why = "operation or batch limit"
            invalid = True
        elif any(type(i) is not int or i not in pending for i in ids) or len(set(ids)) != len(ids):
            why = "invalid or repeated item"
            invalid = True
        elif route.op == Op.VERIFY and view.verifications + len(ids) > contract.verifications:
            why = "verification limit"
        else:
            price = view.prices[len(ids) - 1]
            reserve, extra = completion(len(ids))
            why = contract.violation(spent + price + reserve, steps + 1 + extra, elapsed)
        if not why and any(not d.rejection for d in decisions):
            why = "lower rank"
        decisions.append(Decision(route, price, why, invalid))
    return tuple(decisions)
