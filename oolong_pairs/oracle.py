"""OFFLINE ORACLE ANALYSIS ONLY. Everything in this file reads gold labels.
It must never be imported by a targeting policy; tests/test_isolation.py enforces that.

Two uses:
  1. gold eligibility for scoring;
  2. simulated classifiers (gold + controlled noise) to measure headroom before
     spending on real model calls.
"""
from __future__ import annotations
import random
from typing import Sequence
from .queries import Query, Semantics
from .records import LABELS
from .state import LabelState


def gold_eligibility(q: Query, users, dates, gold_labels, sem: Semantics = Semantics()):
    return dict(LabelState(q, users, dates, gold_labels, sem).elig)


def simulate_classifiers(gold: Sequence[str], cheap_err: float, strong_err: float,
                         conf_auroc: float = 0.75, shared_err: float = 0.5, seed: int = 0):
    """Return (cheap_labels, confidences, strong_labels).

    cheap_err / strong_err : per-record error rates.
    shared_err : P(strong is wrong | cheap is wrong) is raised so that this fraction of
                 strong errors coincide with cheap errors (common-mode ambiguity).
    conf_auroc : how well confidence separates cheap errors from correct labels
                 (0.5 = useless, 1.0 = perfect); shifted-uniform scores.
    """
    rng = random.Random(seed)
    n = len(gold)

    def wrong(lab):
        return rng.choice([x for x in LABELS if x != lab])

    cheap_wrong = [rng.random() < cheap_err for _ in range(n)]
    n_cw = max(1, sum(cheap_wrong))
    # choose strong errors: a share inside cheap errors, the rest outside
    target = strong_err * n
    p_in = min(1.0, shared_err * target / n_cw)
    p_out = max(0.0, (target - p_in * n_cw) / max(1, n - n_cw))
    cheap, strong, conf = [], [], []
    # correct ~ U(0,1)+delta, wrong ~ U(0,1): AUROC = 1 - (1-delta)^2 / 2
    delta = 1 - (2 * (1 - min(max(conf_auroc, 0.5), 1.0))) ** 0.5
    for g, cw in zip(gold, cheap_wrong):
        c = wrong(g) if cw else g
        sw = rng.random() < (p_in if cw else p_out)
        s = (c if (cw and rng.random() < 0.7) else wrong(g)) if sw else g   # shared errors often agree
        cheap.append(c)
        strong.append(s)
        conf.append((rng.random() + (0.0 if cw else delta)) / (1 + delta))
    return cheap, conf, strong


def auroc_errors(conf: Sequence[float], is_error: Sequence[bool]) -> float:
    """AUROC of (1 - confidence) as a detector of classification errors."""
    pos = [1 - c for c, e in zip(conf, is_error) if e]
    neg = [1 - c for c, e in zip(conf, is_error) if not e]
    if not pos or not neg:
        return float("nan")
    allv = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    rank_sum, i = 0.0, 0
    while i < len(allv):                      # average ranks over ties
        j = i
        while j < len(allv) and allv[j][0] == allv[i][0]:
            j += 1
        avg = (i + j + 1) / 2
        rank_sum += avg * sum(t for _, t in allv[i:j])
        i = j
    return (rank_sum - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))
