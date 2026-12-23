"""The E6/E7 selection depends only on the frozen declarative predicates."""

from __future__ import annotations

from e1 import benchmark
from oolong_pairs import data, queries, records, scorer

LENGTH = 32768
WINDOW = 0
COUNT = 787
CONTEXT_SHA = "70c9d7969952ea6208a54268414c38a9449e4d8edaa9cf6e4368a81529e739d3"
PAIRS_SHA = "74f2e36bc23ac18cccbe49f70bd7623f8e5b460f334d89bb9cb65d5e4aabfada"
IDS = (1, 4, 8, 10, 11, 20)
SEEDS = (101, 202, 303)


def selection():
    groups = {"symmetric": [], "symmetric_date": [], "asymmetric": []}
    for i, q in sorted(queries.QUERIES.items()):
        group = "asymmetric" if not q.symmetric else "symmetric_date" if q.a.date_rules else "symmetric"
        groups[group].append(i)
    chosen = {k: [v[0], v[-1]] for k, v in groups.items()}
    if sorted(i for pair in chosen.values() for i in pair) != list(IDS):
        raise ValueError("Frozen panel no longer matches predicate strata")
    return dict(rule="first-last-within-structure-v1", eligible=groups, selected=chosen)


def pins(name):
    if name == "E6":
        return dict(
            context_length=LENGTH,
            window=WINDOW,
            records=COUNT,
            context_sha256=CONTEXT_SHA,
            official_sha256=PAIRS_SHA,
        )
    if name == "E7":
        return dict(
            context_length=benchmark.CONTEXT,
            window=benchmark.WINDOW,
            records=benchmark.COUNT,
            context_sha256=benchmark.CONTEXT_SHA,
            official_sha256=benchmark.PAIRS_SHA,
        )
    raise ValueError("Expected E6 or E7")


def _files(root):
    ctx = data.load_context(root, LENGTH)
    items = data.load_official_pairs(root, LENGTH)
    if (
        ctx.get("synthetic")
        or int(ctx["context_len"]) != LENGTH
        or int(ctx["context_window_id"]) != WINDOW
        or benchmark.digest(ctx) != CONTEXT_SHA
        or benchmark.digest(items) != PAIRS_SHA
        or sorted(int(q["id"]) for q in items) != list(range(1, 21))
    ):
        raise ValueError("Expected pinned 32K context and official questions")
    rows = records.parse_context(ctx["text"], min_parse_rate=1.0)
    if len(rows) != COUNT:
        raise ValueError("Wrong 32K record count")
    return ctx, rows, items


def inputs(root, name):
    if name == "E7":
        ctx = benchmark._context(root)
        rows = benchmark._unlabeled(ctx)
        items = benchmark._official(root)
    elif name == "E6":
        ctx, rows, items = _files(root)
    else:
        raise ValueError("Unknown experiment")
    questions = {int(q["id"]): q["question"] for q in items if int(q["id"]) in IDS}
    if any(r.gold is not None for r in rows):
        raise ValueError("Unexpected labels in inference inputs")
    return ctx["text"], rows, questions


def references(root):
    """Check alignment and exact equivalence for all 20 official answers offline."""
    ctx, rows, items = _files(root)
    labeled = records.parse_context(ctx["text_with_labels"], with_labels=True, min_parse_rate=1.0)
    records.check_alignment(rows, labeled)
    truth = [r.gold for r in labeled]
    targets = {}
    for item in items:
        qid = int(item["id"])
        pairs = scorer.parse_pairs(item["answer"])
        if len(pairs) != len(item["answer"]) or pairs != answer(qid, rows, truth):
            raise ValueError(f"Official 32K answer mismatch at {qid}")
        targets[qid] = pairs
    return truth, targets


def answer(qid, rows, labels):
    return queries.answer(
        queries.QUERIES[qid], [r.user for r in rows], [r.date for r in rows], labels, benchmark.SEMANTICS
    )
