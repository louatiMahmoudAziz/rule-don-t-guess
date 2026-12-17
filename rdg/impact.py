"""Impact estimates never consume future verification outcomes."""

from __future__ import annotations

import random
from dataclasses import dataclass

from .contracts import Contract
from .graph import Graph, Op


@dataclass(frozen=True, slots=True)
class Estimate:
    # Maximum change per action, or signed expected gain for I3.
    scores: dict[int, float]
    joint: tuple[tuple[tuple[int, ...], float], ...] = ()
    capped: int = 0

    @property
    def residual(self):
        # A truncated joint search cannot justify a finite upper bound.
        if self.capped:
            return None
        return max(0, max(self.scores.values(), default=0), max((s for _, s in self.joint), default=0))


def _distribution(graph, i):
    obs = graph.observation(i)
    if not obs.probabilities:
        raise ValueError("I3/I4 require explicit probability vectors for outstanding items")
    return obs.probabilities


def estimate(graph: Graph, contract: Contract) -> Estimate:
    if graph.unclassified:
        raise ValueError("Classification required before impact estimation")
    pending = graph.pending
    if contract.level == "I0":
        return Estimate({i: len(graph.affected((Op.CLASSIFY, i))) for i in pending})
    if contract.level == "I4":
        return _sample(graph, contract)
    scores = {}
    for i in pending:
        if contract.level == "I3":
            key = graph.items[i].key
            alternatives = graph.alternative_flags(i)
            obs = graph.observation(i)
            p = _distribution(graph, i)
            distances = [graph.distance({key: v}) for v in alternatives]
            gain = sum(prob * d for prob, d in zip(p, distances)) * contract.fix_rate
            # Conservative loss bound when a correct label is replaced incorrectly.
            scores[i] = gain - obs.confidence * contract.break_rate * max(distances)
        else:
            scores[i] = graph.single_impact(i)
    if contract.level != "I2":
        return Estimate(scores)

    joint, capped = [], 0
    for key in graph.groups:
        ids, score = graph.joint_impact(key, contract.joint_cap)
        if len(ids) < 2:
            continue
        if score is None:
            capped += 1
            continue
        if score > max(scores[i] for i in ids):
            joint.append((ids, score))
    return Estimate(scores, tuple(joint), capped)


def _sample(graph, contract):
    """Mean marginal answer change when a record is corrected in sampled joint worlds."""
    ids = sorted(graph.pending)
    rng = random.Random(contract.seed)
    weights = {i: _distribution(graph, i) for i in ids}
    values = {i: 0.0 for i in ids}
    for _ in range(contract.samples):
        world = {i: rng.choices(graph.task.labels, weights[i])[0] for i in ids}
        # Common random numbers for both arms of every marginal comparison.
        keys = {graph.items[i].key for i in ids}
        flags = {key: graph.task.predicate(key, graph._summary(key, world)) for key in keys}
        answer = graph.task.combine(graph.flags | flags)
        for i in ids:
            current = graph.observation(i).label
            if world[i] == current:
                continue
            key = graph.items[i].key
            sampled = world[i]
            world[i] = current
            previous = graph.task.predicate(key, graph._summary(key, world))
            world[i] = sampled
            if graph.task.delta:
                d = graph.task.delta(answer, key, previous)
            else:
                d = graph.task.distance(
                    answer, graph.task.combine(graph.flags | flags | {key: previous})
                )
            values[i] += d / contract.samples
    return Estimate(values)
