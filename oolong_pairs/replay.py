"""Offline replay of verification policies.

Inputs per context: cheap labels + confidences, independently obtained strong labels.
A "verification" of record r replaces its cheap label by the cached strong label.
Targeting policies see ONLY cheap labels, confidences, users and dates. Gold
eligibility is passed separately and used only to score each budget point.

Policies
  random       uniform order (averaged over seeds by the caller)
  confidence   lowest confidence first                     (the cascade baseline)
  impact       (1 - c_r) * w_r, recomputed every round; stops when all priorities are 0.
               The stop is a HEURISTIC, not a completeness proof: w_r is a single-record
               sensitivity on provisional labels, so several corrections together (e.g. two
               errors under an exact-count predicate) can change the answer while every w_r is 0.
  impact_fb    as impact, then falls back to confidence order (explicitly named fallback)

Classification failures (label FAIL: no schema-valid reply after retries)
  cheap FAIL   the record counts in no category, confidence 0, and it remains verifiable;
               its sensitivity is taken over all six replacement labels.
  strong FAIL  verifying the record consumes budget and leaves the current label unchanged.
  FAIL never equals a gold label, so a failure can never be scored as a correct classification.

Budgets are VERIFICATION COUNTS (records re-labelled), not API cost. Cost is estimated
separately from logged token usage by scripts/run_replay.py and is labelled as an estimate.
  impact_only  w_r alone (ablation: is the confidence factor doing anything?)
"""
from __future__ import annotations
import random
from dataclasses import dataclass
from typing import Sequence
from .records import FAIL
from .state import LabelState, pair_stats, f1_from_counts

POLICIES = ("random", "confidence", "impact", "impact_fb", "impact_only")
DEFAULT_GRID = (0.0, 0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 1.00)


@dataclass
class Curve:
    budgets: list[int]        # verification-count budget offered at each grid point (records)
    spent: list[int]          # verifications actually executed
    f1: list[float]
    n: int = 0                # records in the context

    def grid_mean(self) -> float:
        """Unweighted mean F1 over the grid points. NOT an area under the curve: the grid is
        denser at small budgets, so this over-weights the low-budget regime."""
        return sum(self.f1) / len(self.f1)

    def auc(self, hi: float = 1.0) -> float:
        """Normalised trapezoidal area under F1 vs budget fraction on [0, hi] (range 0-1).
        F1 is taken at the OFFERED budget, so a policy that stops early keeps its last F1."""
        return trapz_auc([b / self.n for b in self.budgets], self.f1, hi)


def trapz_auc(x: Sequence[float], y: Sequence[float], hi: float = 1.0) -> float:
    area = 0.0
    for (x0, y0), (x1, y1) in zip(zip(x, y), zip(x[1:], y[1:])):
        if x0 >= hi:
            break
        if x1 > hi:                                   # linear interpolation at the cut
            y1 = y0 + (y1 - y0) * (hi - x0) / (x1 - x0); x1 = hi
        area += (x1 - x0) * (y0 + y1) / 2
    return area / hi


def _score(state: LabelState, gold_elig) -> float:
    return f1_from_counts(*pair_stats(state.elig, gold_elig))


def run_policy(policy: str, state: LabelState, conf: Sequence[float], strong: Sequence[str],
               gold_elig: dict, grid: Sequence[float] = DEFAULT_GRID,
               round_frac: float = 0.01, seed: int = 0) -> Curve:
    assert policy in POLICIES
    n = len(state.labels)
    rng = random.Random(seed)
    tie = list(range(n))
    rng.shuffle(tie)                          # seeded, label-blind tie-break
    tie_rank = {i: k for k, i in enumerate(tie)}
    pending = set(range(n))
    round_size = max(1, int(round_frac * n))
    budgets = [int(round(g * n)) for g in grid]
    spent, stopped = 0, False
    out_spent, out_f1 = [], []

    def pick(m: int) -> list[int]:
        nonlocal stopped
        if policy == "random":
            return sorted(pending, key=tie_rank.__getitem__)[:m]
        if policy == "confidence":
            return sorted(pending, key=lambda i: (conf[i], tie_rank[i]))[:m]
        use_conf = policy != "impact_only"
        pr = {i: ((1 - conf[i]) if use_conf else 1.0) * state.impact(i) for i in pending}
        live = [i for i in pending if pr[i] > 0]
        chosen = sorted(live, key=lambda i: (-pr[i], conf[i], tie_rank[i]))[:m]
        if len(chosen) < m:
            if policy == "impact_fb":
                rest = sorted(pending - set(chosen), key=lambda i: (conf[i], tie_rank[i]))
                chosen += rest[: m - len(chosen)]
            elif not chosen:
                stopped = True
        return chosen

    for b in budgets:
        while spent < b and pending and not stopped:
            batch = pick(min(round_size, b - spent))
            if not batch:
                break
            for i in batch:
                if strong[i] != FAIL:        # a failed verification spends budget and changes nothing
                    state.set_label(i, strong[i])
                pending.discard(i)
            spent += len(batch)
        out_spent.append(spent)
        out_f1.append(_score(state, gold_elig))
    return Curve(budgets, out_spent, out_f1, n)
