"""Typed task interpreter and OOLONG adapter. The pilot supplies the query definitions."""

from collections import Counter
from dataclasses import dataclass
from typing import Mapping

from oolong_pairs import queries, records, scorer
from .graph import Item, Task

LABELS = records.LABELS


def extract(context: str) -> tuple[Item, ...]:
    rows = records.parse_context(context, min_parse_rate=1.0)
    return tuple(Item(row.text, row.user, row.date) for row in rows)


def _linked(a, b):
    return (a[0] and b[1]) or (a[1] and b[0])


@dataclass
class Pairs:
    flags: dict
    histogram: Counter

    def materialize(self):
        return queries.construct_pairs(self.flags)

    def delta(self, key, new):
        old = self.flags[key]
        if old == new:
            return 0
        return sum(
            n - (other == old)
            for other, n in self.histogram.items()
            if _linked(other, old) != _linked(other, new)
        )

    def distance(self, other):
        # Joint changes may involve both endpoints. Count each unordered pair once.
        counts = Counter((a, other.flags[key]) for key, a in self.flags.items())
        return (
            sum(
                n * (m - (a == b and x == y))
                for (a, x), n in counts.items()
                for (b, y), m in counts.items()
                if _linked(a, b) != _linked(x, y)
            )
            // 2
        )


def pair_task(query: queries.Query, semantics=queries.Semantics()) -> Task:
    def aggregate(items, labels):
        if any(row.when is None for row in items):
            raise ValueError("Pair queries need dated records")
        return queries.summarize([(label, row.when) for label, row in zip(labels, items)])

    return Task(
        f"pairs:{query.qid}",
        LABELS,
        aggregate,
        lambda key, summary: queries.eligibility(query, *summary, semantics),
        lambda flags: Pairs(flags, Counter(flags.values())),
        Pairs.distance,
        lambda result: "\n".join(scorer.format_pairs(result.materialize())),
        Pairs.delta,
    )


def interpret(spec: str, *, table: Mapping | None = None, labels=LABELS) -> Task:
    """Compile pairs:QID, count:LABEL, mode or join:LABEL to the same graph shape."""
    kind, sep, target = spec.partition(":")
    if kind == "pairs" and target.isdecimal() and int(target) in queries.QUERIES:
        return pair_task(queries.QUERIES[int(target)])

    def histogram(items, values):
        return Counter(v for v in values if v in labels)

    if spec == "mode":

        def winner(counts):
            totals = Counter()
            for count in counts.values():
                totals.update(count)
            return max(labels, key=lambda label: totals[label]) if totals else None

        return Task(spec, labels, histogram, lambda k, v: v, winner, lambda a, b: int(a != b))

    if kind in {"count", "join"} and sep and target in labels:
        if kind == "join" and table is None:
            raise ValueError("join needs a key to weight mapping")
        weights = dict(table) if kind == "join" else None

        def contribution(key, counts):
            # Inner join by group key, then sum over rows passing the label filter.
            return counts[target] * (1 if weights is None else weights.get(key, 0))

        return Task(
            spec,
            labels,
            histogram,
            contribution,
            lambda flags: sum(flags.values()),
            lambda a, b: abs(a - b),
        )
    raise ValueError(f"Unsupported query {spec!r}")
