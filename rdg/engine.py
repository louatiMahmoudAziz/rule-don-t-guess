"""Stateful execution with resource reservations, audit receipts and offline checkpoints."""

from __future__ import annotations

import random
import time
from dataclasses import dataclass
from types import MappingProxyType

from .backends import Backend, Batch
from .contracts import Contract, Cost
from .graph import Graph, Op, FAIL, Observation
from .impact import estimate
from .routes import Decision, Generator, Plan, Rules, View, select


@dataclass(frozen=True)
class Event:
    operation: Op
    decisions: tuple[Decision, ...]
    planning_cost: Cost
    planning_seconds: float
    execution_seconds: float
    residual: float | None
    capped_groups: int
    receipt: Batch | None = None
    refreshed: tuple = ()
    error: str = ""

    @property
    def chosen(self):
        return next((d.route for d in self.decisions if not d.rejection), None)


@dataclass(frozen=True)
class Result:
    status: str
    reason: str
    spent: Cost
    verifications: int
    elapsed: float
    level: str
    residual: float | None
    capped_groups: int
    failed_verifications: tuple[int, ...]
    output: str | None


class Session:
    """A single task and seed. All decisions use the same cost and admission functions."""

    def __init__(
        self,
        graph: Graph,
        contract: Contract,
        backend: Backend,
        generator: Generator | None = None,
        clock=time.monotonic,
    ):
        self.graph, self.contract, self.backend = graph, contract, backend
        self.generator = generator if generator is not None else Rules()
        self.clock = clock
        self.start = clock()
        self.events: list[Event] = []
        self.spent = Cost()
        self.planning_cost = Cost()
        self.verified = 0
        self.steps = 0
        self.terminal = ""
        self.error = ""
        shuffled = list(range(len(graph.items)))
        random.Random(contract.seed).shuffle(shuffled)
        self._tie = MappingProxyType({i: j for j, i in enumerate(shuffled)})
        self._confidence = {}
        self._quote = {}

    def elapsed(self):
        return self.clock() - self.start

    def _timeout(self):
        if self.contract.seconds is None:
            return None
        return max(0, self.contract.seconds - self.elapsed())

    def _price(self, op, size):
        key = op, size
        if key not in self._quote:
            self._quote[key] = self.backend.reserve(op, size)
        return self._quote[key]

    def _completion(self, chosen):
        left = len(self.graph.unclassified)
        if not left:
            return Cost(), 0
        n = self.contract.classify_batch
        full, rem = divmod(left - chosen, n)
        price = self._price(Op.CLASSIFY, n) * full
        if rem:
            price += self._price(Op.CLASSIFY, rem)
        return price, full + bool(rem)

    def _violation(self, reserve=Cost(), extra_steps=0):
        return self.contract.violation(self.spent + reserve, self.steps + extra_steps, self.elapsed())

    def _execute(self, decision):
        route = decision.route
        items = tuple(self.graph.items[i] for i in route.ids)
        try:
            result = self.backend.predict(route, items, self._timeout())
        except (TimeoutError, OSError) as exc:
            result = Batch((Observation(FAIL, 0),) * len(items), decision.reserved, type(exc).__name__)
        self.spent += result.cost
        self.steps += 1
        if route.op == Op.VERIFY:
            self.verified += len(items)
        if not result.cost.within(decision.reserved):
            self.error = "model exceeded its reservation"
        updates = dict(zip(route.ids, result.observations, strict=True))
        refreshed = self.graph.apply(route.op, updates, len(self.events))
        if route.op == Op.CLASSIFY:
            self._confidence.update({i: obs.confidence for i, obs in updates.items()})
        if violation := self._violation():
            self.error = violation
        return result, refreshed

    def advance(self, ceiling: int):
        """Continue to an absolute count checkpoint. An exhausted checkpoint is resumable."""
        c, g = self.contract, self.graph
        if type(ceiling) is not int or not self.verified <= ceiling <= c.verifications:
            raise ValueError("Invalid verification checkpoint")
        while not self.error and not self.terminal:
            if problem := self._violation():
                self.error = problem
                break
            started = self.clock()
            if g.unclassified:
                op = Op.CLASSIFY
                pending = tuple(sorted(g.unclassified))
                limit = min(c.classify_batch, len(pending))
                current = None
            else:
                if not g.pending:
                    self.terminal = "all verifications attempted"
                    break
                if self.verified >= ceiling:
                    break
                op = Op.VERIFY
                pending = tuple(sorted(g.pending))
                limit = min(c.batch, ceiling - self.verified, len(pending))
                current = estimate(g, c)
                if (
                    c.max_residual is not None
                    and current.residual is not None
                    and current.residual <= c.max_residual
                ):
                    self.terminal = f"{c.level} target reached"
                    break

            view = View(
                g.task.name,
                op,
                c,
                self.spent,
                self.verified,
                limit,
                pending,
                MappingProxyType(self._confidence),
                MappingProxyType(current.scores if current else {}),
                current.joint if current else (),
                current.capped if current else 0,
                self._tie,
                tuple(self._price(op, n) for n in range(1, limit + 1)),
            )
            reserve = self.generator.reserve(view)
            if problem := self._violation(reserve, int(bool(reserve.calls))):
                self.terminal = f"planning blocked by {problem}"
                break
            try:
                plan = self.generator.generate(view, self._timeout())
            except (TimeoutError, OSError) as exc:
                plan = Plan((), reserve, type(exc).__name__)
            self.spent += plan.cost
            self.planning_cost += plan.cost
            if not plan.cost.within(reserve):
                self.error = "generator exceeded its reservation"
            elif plan.error:
                self.error = f"generator failed ({plan.error})"
            elif problem := self._violation():
                self.error = problem
            decisions = (
                select(
                    view,
                    plan.routes,
                    spent=self.spent,
                    steps=self.steps,
                    elapsed=self.elapsed(),
                    estimate=current,
                    completion=self._completion,
                )
                if not self.error
                else ()
            )
            chosen = next((d for d in decisions if not d.rejection), None)
            planned = self.clock()
            receipt, refreshed = None, ()
            if not self.error:
                if chosen is None:
                    constraints = [d.rejection for d in decisions if not d.invalid]
                    if constraints:
                        self.terminal = f"no admissible route ({constraints[0]})"
                    else:
                        self.error = "generator supplied no valid route"
                elif chosen.route.op == Op.FORMAT:
                    self.terminal = chosen.route.reason
                elif problem := self._violation(chosen.reserved, 1):
                    self.error = problem
                else:
                    receipt, refreshed = self._execute(chosen)
            self.events.append(
                Event(
                    op,
                    decisions,
                    plan.cost,
                    planned - started,
                    self.clock() - planned,
                    current.residual if current else None,
                    current.capped if current else 0,
                    receipt,
                    refreshed,
                    self.error,
                )
            )

    def run(self) -> Result:
        self.advance(self.contract.verifications)
        g, c = self.graph, self.contract
        reason = self.error or self.terminal or "verification budget reached"
        residual, capped = None, 0
        output = None
        if self.error:
            status = "failed"
        elif g.unclassified:
            status = "abstained"
        else:
            final = estimate(g, c)
            residual, capped = None if g.failed else final.residual, final.capped
            missing = any(g.observation(i).label == FAIL for i in range(len(g.items)))
            if missing:
                status, reason = "abstained", "unresolved classification failure"
            elif c.max_residual is not None and (
                g.failed or residual is None or residual > c.max_residual
            ):
                status, reason = "abstained", f"{c.level} target unconfirmed ({reason})"
            else:
                status = "complete"
                output = g.render()
        if violation := self._violation():
            status, reason, output = "failed", violation, None
        return Result(
            status,
            reason,
            self.spent,
            self.verified,
            self.elapsed(),
            c.level,
            residual,
            capped,
            tuple(sorted(g.failed)),
            output,
        )
