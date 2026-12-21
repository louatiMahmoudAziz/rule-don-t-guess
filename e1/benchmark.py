"""Pinned benchmark I/O and offline evaluation. No model calls in this module."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

from oolong_pairs import data, queries, records, scorer

CONTEXT = 16384
COUNT = 388
WINDOW = 12
SEMANTICS = queries.Semantics(strict_dates=True, vacuous_date_ok=True)
# Canonical JSON hashes of the pilot files, independent of whitespace, newlines and object key order.
CONTEXT_SHA = "03c443e1d00d502772e7974a5f9b44c0f723d5a99400acfe8e751084e82a9cea"
PAIRS_SHA = "1328e1b3e70cdb2de63602fddce5b44288143261453b78615d0099e9e6968081"


def digest(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


@dataclass(frozen=True)
class Question:
    idx: int
    text: str


def _context(root: Path):
    ctx = data.load_context(root, CONTEXT)
    if ctx.get("synthetic") or digest(ctx) != CONTEXT_SHA:
        raise ValueError("Expected the original 16K TREC context (window 12)")
    if int(ctx["context_len"]) != CONTEXT or int(ctx["context_window_id"]) != WINDOW:
        raise ValueError("Wrong window")
    return ctx


def _unlabeled(ctx):
    rows = records.parse_context(ctx["text"], min_parse_rate=1.0)
    if len(rows) != COUNT:
        raise ValueError(f"Expected {COUNT} questions, found {len(rows)}")
    return rows


def _official(root):
    items = data.load_official_pairs(root, CONTEXT)
    if digest(items) != PAIRS_SHA or sorted(int(it["id"]) for it in items) != list(range(1, 21)):
        raise ValueError("Expected the original 20 official 16K pair queries")
    return items


def questions(root):
    """Expose only the fields required by the original classification prompt."""
    _official(root)  # Check the pinned answer file before any GPU work. Retain no answers.
    rows = _unlabeled(_context(root))
    return tuple(Question(r.idx, r.text) for r in rows)


def references(root):
    """Check record alignment and reproduce every official answer with the frozen semantics."""
    ctx = _context(root)
    rows = _unlabeled(ctx)
    labeled = records.parse_context(ctx["text_with_labels"], with_labels=True, min_parse_rate=1.0)
    records.check_alignment(rows, labeled)
    users = [r.user for r in rows]
    dates = [r.date for r in rows]
    truth = [r.gold for r in labeled]
    targets = {}
    for item in _official(root):
        qid = int(item["id"])
        target = scorer.parse_pairs(item["answer"])
        if len(target) != len(item["answer"]) or target != queries.answer(
            queries.QUERIES[qid], users, dates, truth, SEMANTICS
        ):
            raise ValueError(f"Official answer mismatch at query {qid}")
        targets[qid] = target
    return users, dates, truth, targets


def score(rows, reference):
    """Reuse one pass of predictions across all 20 deterministic answers."""
    start = time.perf_counter()
    users, dates, truth, targets = reference
    if [row["idx"] for row in rows] != list(range(COUNT)):
        raise ValueError("Missing, duplicated or out-of-order predictions")
    labels = [row["label"] if row["label"] is not None else records.FAIL for row in rows]
    if any(label not in (*records.LABELS, records.FAIL) for label in labels):
        raise ValueError("Invalid classification")
    correct = sum(pred == gold for pred, gold in zip(labels, truth, strict=True))
    results = []
    for qid, target in sorted(targets.items()):
        tick = time.perf_counter()
        pairs = queries.answer(queries.QUERIES[qid], users, dates, labels, SEMANTICS)
        # Persist the actual predicted answer, independent of the reference set.
        answer = scorer.format_pairs(pairs)
        precision, recall, f1 = scorer.prf(pairs, target)
        results.append(
            dict(
                query_id=qid,
                answer=answer,
                predicted_pairs=len(pairs),
                reference_pairs=len(target),
                true_positives=len(pairs & target),
                precision=precision,
                recall=recall,
                f1=f1,
                scoring_seconds=time.perf_counter() - tick,
            )
        )
    macro = {k: mean(q[k] for q in results) for k in ("precision", "recall", "f1")}
    return dict(
        classification_accuracy=correct / COUNT,
        correct=correct,
        failed_records=labels.count(records.FAIL),
        macro=macro,
        queries=results,
        scoring_seconds=time.perf_counter() - start,
    )
