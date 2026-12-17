"""The 20 OOLONG-Pairs queries as declarative specs, plus the interpreter.

PROVENANCE WARNING: these specs were transcribed from a secondary copy of the RLM
paper appendix (arXiv:2512.24601), not from the official `questions.json`.
scripts/gate1_verify.py prints each official question next to its spec and checks
that the spec reproduces the official gold answers. Until that passes, treat every
spec as unverified.

Open semantic choices (resolved empirically by Gate 1, see `Semantics`):
  * is "after/before <date>" strict or inclusive?
  * does "all instances that are X must be after D" hold vacuously for a user with no X?
"""
from __future__ import annotations
from dataclasses import dataclass
from datetime import date
from typing import Optional, Sequence
from .records import LABELS

L = {l: i for i, l in enumerate(LABELS)}


@dataclass(frozen=True)
class Atom:
    label: str
    op: str      # ">=" or "=="
    n: int


@dataclass(frozen=True)
class DateRule:
    label: str
    direction: str   # "after" or "before"
    when: date


@dataclass(frozen=True)
class Role:
    mode: str                      # "any" (disjunction) or "all" (conjunction)
    atoms: tuple[Atom, ...]
    date_rules: tuple[DateRule, ...] = ()


@dataclass(frozen=True)
class Query:
    qid: int
    a: Role
    b: Optional[Role] = None       # None => symmetric ("both users ...")

    @property
    def symmetric(self) -> bool:
        return self.b is None


@dataclass(frozen=True)
class Semantics:
    strict_dates: bool = True
    vacuous_date_ok: bool = True


def _any(*labels, dr=()):
    return Role("any", tuple(Atom(l, ">=", 1) for l in labels), tuple(dr))


def _all(*atoms):
    return Role("all", tuple(Atom(*a) for a in atoms))


QUERIES: dict[int, Query] = {q.qid: q for q in [
    Query(1, _any("NUM", "LOC")),
    Query(2, _any("ENTY", "HUM")),
    Query(3, _any("DESC", "ABBR")),
    Query(4, _any("HUM", "LOC", dr=[DateRule("HUM", "after", date(2023, 1, 6))])),
    Query(5, _any("ENTY", "NUM", dr=[DateRule("ENTY", "before", date(2023, 3, 15))])),
    Query(6, _any("LOC", "ABBR")),
    Query(7, _any("DESC", "NUM", dr=[DateRule("NUM", "after", date(2023, 2, 1))])),
    Query(8, _any("HUM", "DESC")),
    Query(9, _any("ENTY", "LOC", dr=[DateRule("LOC", "after", date(2023, 4, 10))])),
    Query(10, _any("NUM", "ABBR", dr=[DateRule("ABBR", "before", date(2023, 5, 20))])),
    Query(11, _all(("ENTY", ">=", 1), ("ABBR", ">=", 1)), _all(("ENTY", "==", 1))),
    Query(12, _all(("NUM", ">=", 2)), _all(("LOC", ">=", 1), ("HUM", ">=", 1))),
    Query(13, _all(("DESC", "==", 1)), _all(("ABBR", ">=", 1), ("ENTY", ">=", 1))),
    Query(14, _all(("HUM", ">=", 1), ("NUM", ">=", 1)), _all(("LOC", "==", 2))),
    Query(15, _all(("ENTY", ">=", 1), ("LOC", ">=", 1), ("ABBR", ">=", 1)), _all(("NUM", "==", 1))),
    Query(16, _all(("DESC", ">=", 1), ("HUM", ">=", 1)), _all(("ENTY", ">=", 2), ("ABBR", "==", 1))),
    Query(17, _all(("NUM", "==", 1)), _all(("LOC", ">=", 1), ("DESC", ">=", 1))),
    Query(18, _all(("ABBR", ">=", 1), ("HUM", "==", 1)), _all(("ENTY", ">=", 1), ("NUM", ">=", 1))),
    Query(19, _all(("LOC", ">=", 2), ("ENTY", ">=", 1)), _all(("DESC", "==", 1), ("ABBR", "==", 1))),
    Query(20, _all(("NUM", ">=", 1), ("HUM", ">=", 1)), _all(("LOC", ">=", 1), ("ENTY", ">=", 1), ("ABBR", "==", 1))),
]}


# A user summary is (counts[6], dates_by_label[6] -> list[date]).
def summarize(labels_dates: Sequence[tuple[str, date]]):
    counts = [0] * 6
    dates: list[list[date]] = [[] for _ in range(6)]
    for lab, d in labels_dates:
        if lab not in L:          # FAIL: counted in no category
            continue
        i = L[lab]
        counts[i] += 1
        dates[i].append(d)
    return counts, dates


def role_holds(role: Role, counts, dates, sem: Semantics) -> bool:
    def atom(a: Atom) -> bool:
        c = counts[L[a.label]]
        return c >= a.n if a.op == ">=" else c == a.n
    ok = any(map(atom, role.atoms)) if role.mode == "any" else all(map(atom, role.atoms))
    if not ok:
        return False
    for dr in role.date_rules:
        ds = dates[L[dr.label]]
        if not ds:
            if not sem.vacuous_date_ok:
                return False
            continue
        if dr.direction == "after":
            good = min(ds) > dr.when if sem.strict_dates else min(ds) >= dr.when
        else:
            good = max(ds) < dr.when if sem.strict_dates else max(ds) <= dr.when
        if not good:
            return False
    return True


def eligibility(q: Query, counts, dates, sem: Semantics) -> tuple[bool, bool]:
    """(holds role A, holds role B). For symmetric queries both are the same."""
    a = role_holds(q.a, counts, dates, sem)
    return (a, a) if q.b is None else (a, role_holds(q.b, counts, dates, sem))


def construct_pairs(elig: dict[int, tuple[bool, bool]]) -> set[tuple[int, int]]:
    """All unordered pairs (lower id first) where one user holds A and the other holds B."""
    a_users = sorted(u for u, (a, _) in elig.items() if a)
    b_users = sorted(u for u, (_, b) in elig.items() if b)
    out = set()
    for u in a_users:
        for v in b_users:
            if u != v:
                out.add((u, v) if u < v else (v, u))
    return out


def answer(q: Query, users: Sequence[int], dates: Sequence[date], labels: Sequence[str],
           sem: Semantics = Semantics()) -> set[tuple[int, int]]:
    by_user: dict[int, list] = {}
    for u, d, lab in zip(users, dates, labels):
        by_user.setdefault(u, []).append((lab, d))
    elig = {u: eligibility(q, *summarize(v), sem) for u, v in by_user.items()}
    return construct_pairs(elig)
