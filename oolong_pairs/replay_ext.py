"""Extended offline replay runner for the decomposition study (item 1, December 2026).

NOT part of the frozen comparison harness and NOT the preregistered replay: `replay.py` is left
unchanged. This module re-implements the same loop so that it can (a) add STATIC impact
priorities and (b) log every verification. tests/test_replay_ext.py checks that the policies it
shares with `replay.py` produce identical curves.

Like `replay.py`, nothing here reads gold labels: gold eligibility is passed in only to score each
budget point. Budgets are verification COUNTS (records re-labelled), not API cost.

Policy names (priority, recomputation, what happens when no record has positive priority)
  confidence         1 - c_r                     -        (never runs out)
  random             seeded order                -        (never runs out)
  static_stop        (1 - c_r) * w_r(t=0)        never    stop
  static_fb          (1 - c_r) * w_r(t=0)        never    confidence order
  static_only_fb     w_r(t=0)                    never    confidence order
  dynamic_stop       (1 - c_r) * w_r(t)          every round   stop     (= replay "impact")
  dynamic_fb         (1 - c_r) * w_r(t)          every round   confidence order (= "impact_fb")
  dynamic_only_stop  w_r(t)                      every round   stop     (= "impact_only")
  dynamic_only_fb    w_r(t)                      every round   confidence order

w_r(t=0) is computed once from the cheap labels. Static policies therefore keep verifying records
whose impact has since fallen to zero, and never promote records whose impact has since risen;
the log records the CURRENT impact of every pick so that this can be measured.
"""
from __future__ import annotations
import random
from dataclasses import dataclass, field
from typing import Sequence
from .records import FAIL
from .replay import Curve, _score
from .state import LabelState

POLICIES = ("random", "confidence", "static_stop", "static_fb", "static_only_fb",
            "dynamic_stop", "dynamic_fb", "dynamic_only_stop", "dynamic_only_fb")
SAME_AS_REPLAY = {"random": "random", "confidence": "confidence", "dynamic_stop": "impact",
                  "dynamic_fb": "impact_fb", "dynamic_only_stop": "impact_only"}


@dataclass
class Pick:
    idx: int
    order: int          # 0-based position in the verification sequence
    w0: int             # impact at t = 0 (cheap labels)
    w_now: int          # impact under the state at the time of the pick
    changed: bool       # did the strong label differ from the current label?


@dataclass
class ExtCurve(Curve):
    picks: list[Pick] = field(default_factory=list)
    stopped_at: int | None = None     # verifications executed when a stop policy ran out


def run_ext(policy: str, state: LabelState, conf: Sequence[float], strong: Sequence[str],
            gold_elig: dict, grid: Sequence[float], round_frac: float = 0.01, seed: int = 0,
            log: bool = True) -> ExtCurve:
    assert policy in POLICIES, policy
    n = len(state.labels)
    rng = random.Random(seed)
    tie = list(range(n))
    rng.shuffle(tie)                                   # seeded, label-blind tie-break (as replay.py)
    tie_rank = {i: k for k, i in enumerate(tie)}
    pending = set(range(n))
    round_size = max(1, int(round_frac * n))
    budgets = [int(round(g * n)) for g in grid]
    w0 = [state.impact(i) for i in range(n)]
    static = policy.startswith("static")
    use_conf = "_only" not in policy
    fallback = policy.endswith("_fb")
    if static:
        pr0 = {i: ((1 - conf[i]) if use_conf else 1.0) * w0[i] for i in range(n)}
        static_order = sorted((i for i in range(n) if pr0[i] > 0), key=lambda i: (-pr0[i], conf[i], tie_rank[i]))
    spent, stopped, stopped_at = 0, False, None
    out_spent, out_f1, picks = [], [], []

    def pick(m: int) -> list[int]:
        nonlocal stopped
        if policy == "random":
            return sorted(pending, key=tie_rank.__getitem__)[:m]
        if policy == "confidence":
            return sorted(pending, key=lambda i: (conf[i], tie_rank[i]))[:m]
        if static:
            chosen = [i for i in static_order if i in pending][:m]
        else:
            pr = {i: ((1 - conf[i]) if use_conf else 1.0) * state.impact(i) for i in pending}
            live = [i for i in pending if pr[i] > 0]
            chosen = sorted(live, key=lambda i: (-pr[i], conf[i], tie_rank[i]))[:m]
        if len(chosen) < m:
            if fallback:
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
            if log:                                       # impacts BEFORE this batch is applied
                now = {i: state.impact(i) for i in batch}
            for i in batch:
                if log:
                    picks.append(Pick(i, len(picks), w0[i], now[i],
                                      strong[i] != FAIL and strong[i] != state.labels[i]))
                if strong[i] != FAIL:
                    state.set_label(i, strong[i])
                pending.discard(i)
            spent += len(batch)
        if stopped and stopped_at is None:
            stopped_at = spent
        out_spent.append(spent)
        out_f1.append(_score(state, gold_elig))
    return ExtCurve(budgets, out_spent, out_f1, n, picks, stopped_at)
