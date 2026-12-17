"""Label state for one (context, query): user eligibility, pair-set statistics,
and the provisional pair-set sensitivity w_r of each record.

Nothing here reads gold labels. Pair counts are computed from user eligibility
classes, so no pair set is enumerated (pair sets grow quadratically in users).
"""
from __future__ import annotations
from collections import Counter
from datetime import date
from typing import Sequence
from .queries import Query, Semantics, eligibility, L
from .records import LABELS


def pair_in(t1: tuple[bool, bool], t2: tuple[bool, bool]) -> bool:
    """Is the unordered pair of two users with (A,B) flags t1, t2 in the answer?"""
    return (t1[0] and t2[1]) or (t2[0] and t1[1])


class LabelState:
    def __init__(self, q: Query, users: Sequence[int], dates: Sequence[date],
                 labels: Sequence[str], sem: Semantics = Semantics()):
        self.q, self.sem = q, sem
        self.users, self.dates = list(users), list(dates)
        self.labels = list(labels)
        self.recs_of: dict[int, list[int]] = {}
        for i, u in enumerate(self.users):
            self.recs_of.setdefault(u, []).append(i)
        self.elig: dict[int, tuple[bool, bool]] = {}
        self.cls: Counter = Counter()
        self._trans: dict[int, frozenset] = {}     # record -> distinct flag outcomes over alternatives
        for u in self.recs_of:
            self.elig[u] = self._elig_user(u)
            self.cls[self.elig[u]] += 1

    # -- summaries -------------------------------------------------------
    def _summary(self, u: int, override: tuple[int, str] | None = None):
        counts = [0] * 6
        dts: list[list[date]] = [[] for _ in range(6)]
        for i in self.recs_of[u]:
            lab = override[1] if override and override[0] == i else self.labels[i]
            if lab not in L:      # FAIL: counted in no category
                continue
            k = L[lab]
            counts[k] += 1
            dts[k].append(self.dates[i])
        return counts, dts

    def _elig_user(self, u: int, override=None) -> tuple[bool, bool]:
        return eligibility(self.q, *self._summary(u, override), self.sem)

    def set_label(self, i: int, lab: str) -> None:
        if lab == self.labels[i]:
            return
        u = self.users[i]
        self.labels[i] = lab
        new = self._elig_user(u)
        if new != self.elig[u]:
            self.cls[self.elig[u]] -= 1
            self.cls[new] += 1
            self.elig[u] = new
        for j in self.recs_of[u]:            # this user's cached transitions are stale
            self._trans.pop(j, None)

    # -- sensitivity -----------------------------------------------------
    def _partner_delta(self, u: int, new: tuple[bool, bool]) -> int:
        """|partners(u) under new flags  XOR  partners(u) under current flags|."""
        old = self.elig[u]
        if new == old:
            return 0
        d = 0
        for t, n in self.cls.items():
            n -= (t == old)                  # exclude u itself
            if n > 0 and pair_in(old, t) != pair_in(new, t):
                d += n
        return d

    def impact(self, i: int) -> int:
        """w_r = max over replacement labels of |pair set XOR pair set after replacement|,
        conditional on the CURRENT (provisional) labels of all other records."""
        tr = self._trans.get(i)
        if tr is None:
            u = self.users[i]
            tr = frozenset(self._elig_user(u, (i, a)) for a in LABELS if a != self.labels[i])
            self._trans[i] = tr
        u = self.users[i]
        return max(self._partner_delta(u, t) for t in tr)


def pair_stats(pred: dict[int, tuple[bool, bool]], gold: dict[int, tuple[bool, bool]]):
    """(|pred|, |gold|, |pred & gold|) from per-user eligibility, without enumeration."""
    cls = Counter((pred[u], gold[u]) for u in gold)
    keys = list(cls)
    n_pred = n_gold = n_both = 0
    for a in range(len(keys)):
        for b in range(a, len(keys)):
            (p1, g1), (p2, g2) = keys[a], keys[b]
            n = cls[keys[a]] * (cls[keys[a]] - 1) // 2 if a == b else cls[keys[a]] * cls[keys[b]]
            if n == 0:
                continue
            ip, ig = pair_in(p1, p2), pair_in(g1, g2)
            n_pred += n * ip
            n_gold += n * ig
            n_both += n * (ip and ig)
    return n_pred, n_gold, n_both


def f1_from_counts(n_pred: int, n_gold: int, n_both: int) -> float:
    if n_pred == 0 and n_gold == 0:
        return 1.0
    return 2 * n_both / (n_pred + n_gold) if (n_pred + n_gold) else 0.0
