"""Typed, layered computation graph. Only the executor can supply observations."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from enum import StrEnum
from itertools import product
from math import isclose, isfinite
from typing import Any, Hashable

FAIL = "FAIL"


class Op(StrEnum):
    SPLIT = "Split"
    EXTRACT = "Extract"
    CLASSIFY = "Classify"
    VERIFY = "Verify"
    AGGREGATE = "GroupAggregate"
    PREDICATE = "Predicate"
    COMBINE = "Combine"
    FORMAT = "Format"


@dataclass(frozen=True, slots=True)
class Item:
    text: str
    key: Hashable
    when: date | None = None

    def __post_init__(self):
        if not isinstance(self.text, str) or not isinstance(self.key, (str, int)):
            raise ValueError("Expected text and a string or integer group key")
        if self.when is not None and not isinstance(self.when, date):
            raise ValueError("Invalid record date")


@dataclass(frozen=True, slots=True)
class Observation:
    label: str
    confidence: float
    # Explicit probabilities in Task.labels order, required by I3.
    probabilities: tuple[float, ...] = ()
    source: str = ""

    def validate(self, labels: tuple[str, ...]):
        if self.label not in labels and self.label != FAIL:
            raise ValueError(f"Unknown label {self.label!r}")
        if (
            type(self.confidence) not in (float, int)
            or not 0 <= self.confidence <= 1
            or (self.label == FAIL and self.confidence != 0)
        ):
            raise ValueError("Invalid classification confidence")
        p = self.probabilities
        if p:
            if (
                len(p) != len(labels)
                or not all(type(v) in (float, int) and 0 <= v <= 1 for v in p)
                or not isclose(sum(p), 1, abs_tol=1e-6)
            ):
                raise ValueError("Invalid probability distribution")
            if self.label != FAIL and not isclose(
                p[labels.index(self.label)], self.confidence, abs_tol=1e-6
            ):
                raise ValueError("Confidence and distribution disagree")


@dataclass(frozen=True)
class Task:
    """Task-specific pure functions plug into one graph shape. Group keys must be stable."""

    name: str
    labels: tuple[str, ...]
    aggregate: Callable[[tuple[Item, ...], tuple[str, ...]], Any]
    predicate: Callable[[Hashable, Any], Any]
    combine: Callable[[Mapping], Any]
    distance: Callable[[Any, Any], float]
    format: Callable[[Any], str] = str
    # Optional exact fast path for single-group counterfactuals.
    delta: Callable[[Any, Hashable, Any], float] | None = None

    def __post_init__(self):
        if len(set(self.labels)) != len(self.labels) or len(self.labels) < 2 or FAIL in self.labels:
            raise ValueError("Expected distinct labels excluding FAIL")


Node = tuple[Op, Hashable]


@dataclass(slots=True)
class Value:
    value: Any
    revision: int = 0
    dirty: bool = False
    # Event ids point to the complete per-batch receipts in the executor trace.
    events: list[int] = field(default_factory=list)


class Graph:
    """Nodes hold values. Verification updates the original classification node in place."""

    def __init__(self, task: Task, items: Sequence[Item]):
        if not items or not all(type(x) is Item for x in items):
            raise ValueError("Expected a nonempty sequence of extracted items")
        self.task = task
        self.items = tuple(items)
        self.groups = defaultdict(list)
        self.nodes: dict[Node, Value] = {}
        self.children: dict[Node, set[Node]] = defaultdict(set)
        self._add((Op.SPLIT, 0), self.items)
        for i, item in enumerate(items):
            self.groups[item.key].append(i)
            self._add((Op.EXTRACT, i), item, (Op.SPLIT, 0))
            self._add((Op.CLASSIFY, i), None, (Op.EXTRACT, i))
        for key, ids in self.groups.items():
            self._add((Op.AGGREGATE, key), None, *((Op.CLASSIFY, i) for i in ids))
            self._add((Op.PREDICATE, key), None, (Op.AGGREGATE, key))
        self._add((Op.COMBINE, 0), None, *((Op.PREDICATE, k) for k in self.groups))
        self._add((Op.FORMAT, 0), None, (Op.COMBINE, 0))
        self.pending = set(range(len(items)))
        self.unclassified = set(self.pending)
        self.failed: set[int] = set()
        self.flags: dict[Hashable, Any] = {}
        self._alternatives: dict[int, tuple] = {}
        self._changes: dict[int, list] = {}
        self._joint_flags: dict[Hashable, list] = {}
        self._group_items = {k: tuple(self.items[i] for i in ids) for k, ids in self.groups.items()}

    def _add(self, name, value, *parents):
        self.nodes[name] = Value(value, dirty=value is None)
        for parent in parents:
            self.children[parent].add(name)

    def affected(self, *changed: Node) -> set[Node]:
        todo = list(changed)
        result = set()
        while todo:
            node = todo.pop()
            for child in self.children.get(node, ()):
                if child not in result:
                    result.add(child)
                    todo.append(child)
        return result

    def observation(self, i: int) -> Observation:
        return self.nodes[Op.CLASSIFY, i].value

    def _write(self, name, value, event):
        node = self.nodes[name]
        node.value, node.dirty = value, False
        node.revision += 1
        node.events.append(event)

    def _summary(self, key, changes: dict[int, str]):
        labels = tuple(
            changes[i] if i in changes else self.observation(i).label for i in self.groups[key]
        )
        return self.task.aggregate(self._group_items[key], labels)

    def apply(self, op: Op, batch: Mapping[int, Observation], event: int) -> tuple:
        """Validate the entire batch first. Failed verifications still consume their attempt."""
        if op not in (Op.CLASSIFY, Op.VERIFY) or not batch or (op == Op.VERIFY and self.unclassified):
            raise ValueError("Expected a non-empty model operation")
        for i, obs in batch.items():
            if (
                type(i) is not int
                or i not in self.pending
                or (i in self.unclassified) != (op == Op.CLASSIFY)
            ):
                raise ValueError(f"Illegal {op} on item {i}")
            obs.validate(self.task.labels)
        changed = set()
        for i, obs in batch.items():
            previous = self.observation(i)
            if op == Op.VERIFY:
                self.pending.remove(i)
                # Even an unchanged label reduces the joint search space.
                self._joint_flags.pop(self.items[i].key, None)
                if obs.label == FAIL:
                    self.failed.add(i)
                    self.nodes[Op.CLASSIFY, i].events.append(event)
                    continue
            else:
                self.unclassified.remove(i)
            self._write((Op.CLASSIFY, i), obs, event)
            if previous is None or previous.label != obs.label:
                changed.add(self.items[i].key)
        if self.unclassified:
            return ()
        if not self.flags:
            changed = self.groups.keys()
        if not changed:
            return ()
        # Dirty work is scoped to the changed groups. Recompute the shared reducer once.
        for k in changed:
            for j in self.groups[k]:
                self._alternatives.pop(j, None)
                self._changes.pop(j, None)
            summary = self._summary(k, {})
            self.flags[k] = self.task.predicate(k, summary)
            self._write((Op.AGGREGATE, k), summary, event)
            self._write((Op.PREDICATE, k), self.flags[k], event)
        self._write((Op.COMBINE, 0), self.task.combine(self.flags.copy()), event)
        self.nodes[Op.FORMAT, 0].dirty = True
        return tuple(sorted(changed, key=str))

    @property
    def answer(self):
        if self.unclassified:
            raise ValueError("Incomplete classification")
        return self.nodes[Op.COMBINE, 0].value

    def render(self) -> str:
        node = self.nodes[Op.FORMAT, 0]
        if node.dirty:
            self._write(
                (Op.FORMAT, 0), self.task.format(self.answer), self.nodes[Op.COMBINE, 0].events[-1]
            )
        return node.value

    def alternative_flags(self, i: int) -> tuple:
        """Cache local transitions only. Global impact can change when another group changes."""
        if i not in self._alternatives:
            key = self.items[i].key
            self._alternatives[i] = tuple(
                self.task.predicate(key, self._summary(key, {i: label}))
                if label != self.observation(i).label
                else self.flags[key]
                for label in self.task.labels
            )
        return self._alternatives[i]

    def distance(self, replacements: dict) -> float:
        if not replacements:
            return 0
        if len(replacements) == 1 and self.task.delta:
            key, value = next(iter(replacements.items()))
            d = self.task.delta(self.answer, key, value)
        else:
            d = self.task.distance(self.answer, self.task.combine(self.flags | replacements))
        if not isfinite(d) or d < 0:
            raise ValueError("Invalid answer distance")
        return d

    def single_impact(self, i: int) -> float:
        key = self.items[i].key
        if i not in self._changes:
            changes = []
            for value in self.alternative_flags(i):
                if value != self.flags[key] and value not in changes:
                    changes.append(value)
            self._changes[i] = changes
        return max((self.distance({key: v}) for v in self._changes[i]), default=0)

    def counterfactual(self, changes: dict[int, str]) -> float:
        keys = {self.items[i].key for i in changes}
        return self.distance({k: self.task.predicate(k, self._summary(k, changes)) for k in keys})

    def joint_impact(self, key, cap: int) -> tuple[tuple[int, ...], float | None]:
        """Enumerate local outcomes once per group revision. Re-score in the current global state."""
        ids = tuple(i for i in self.groups[key] if i in self.pending)
        if len(ids) < 2:
            return ids, 0
        choices = []
        combinations = 1
        for i in ids:
            options = self.task.labels + ((FAIL,) if self.observation(i).label == FAIL else ())
            combinations *= len(options)
            if combinations > cap:
                return ids, None
            choices.append(options)
        if key not in self._joint_flags:
            outcomes = []
            for values in product(*choices):
                summary = self._summary(key, dict(zip(ids, values)))
                flag = self.task.predicate(key, summary)
                if flag != self.flags[key] and flag not in outcomes:
                    outcomes.append(flag)
            self._joint_flags[key] = outcomes
        return ids, max((self.distance({key: value}) for value in self._joint_flags[key]), default=0)
