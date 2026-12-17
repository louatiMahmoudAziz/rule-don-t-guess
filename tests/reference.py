"""Independent brute-force reference for the 20 queries: written out long-hand per query,
checks every pair directly, shares no code with oolong_pairs.queries. Test code (uses gold labels).
Assumes strict dates and vacuous satisfaction of 'all instances' rules."""
from collections import defaultdict
from datetime import date
from itertools import combinations


def _c(recs, lab):
    return sum(1 for _, l in recs if l == lab)


def _all_after(recs, lab, d):
    return all(dt > d for dt, l in recs if l == lab)


def _all_before(recs, lab, d):
    return all(dt < d for dt, l in recs if l == lab)


SYM = {
    1: lambda r: _c(r, "NUM") >= 1 or _c(r, "LOC") >= 1,
    2: lambda r: _c(r, "ENTY") >= 1 or _c(r, "HUM") >= 1,
    3: lambda r: _c(r, "DESC") >= 1 or _c(r, "ABBR") >= 1,
    4: lambda r: (_c(r, "HUM") >= 1 or _c(r, "LOC") >= 1) and _all_after(r, "HUM", date(2023, 1, 6)),
    5: lambda r: (_c(r, "ENTY") >= 1 or _c(r, "NUM") >= 1) and _all_before(r, "ENTY", date(2023, 3, 15)),
    6: lambda r: _c(r, "LOC") >= 1 or _c(r, "ABBR") >= 1,
    7: lambda r: (_c(r, "DESC") >= 1 or _c(r, "NUM") >= 1) and _all_after(r, "NUM", date(2023, 2, 1)),
    8: lambda r: _c(r, "HUM") >= 1 or _c(r, "DESC") >= 1,
    9: lambda r: (_c(r, "ENTY") >= 1 or _c(r, "LOC") >= 1) and _all_after(r, "LOC", date(2023, 4, 10)),
    10: lambda r: (_c(r, "NUM") >= 1 or _c(r, "ABBR") >= 1) and _all_before(r, "ABBR", date(2023, 5, 20)),
}
ASYM = {
    11: (lambda r: _c(r, "ENTY") >= 1 and _c(r, "ABBR") >= 1, lambda r: _c(r, "ENTY") == 1),
    12: (lambda r: _c(r, "NUM") >= 2, lambda r: _c(r, "LOC") >= 1 and _c(r, "HUM") >= 1),
    13: (lambda r: _c(r, "DESC") == 1, lambda r: _c(r, "ABBR") >= 1 and _c(r, "ENTY") >= 1),
    14: (lambda r: _c(r, "HUM") >= 1 and _c(r, "NUM") >= 1, lambda r: _c(r, "LOC") == 2),
    15: (lambda r: _c(r, "ENTY") >= 1 and _c(r, "LOC") >= 1 and _c(r, "ABBR") >= 1, lambda r: _c(r, "NUM") == 1),
    16: (lambda r: _c(r, "DESC") >= 1 and _c(r, "HUM") >= 1, lambda r: _c(r, "ENTY") >= 2 and _c(r, "ABBR") == 1),
    17: (lambda r: _c(r, "NUM") == 1, lambda r: _c(r, "LOC") >= 1 and _c(r, "DESC") >= 1),
    18: (lambda r: _c(r, "ABBR") >= 1 and _c(r, "HUM") == 1, lambda r: _c(r, "ENTY") >= 1 and _c(r, "NUM") >= 1),
    19: (lambda r: _c(r, "LOC") >= 2 and _c(r, "ENTY") >= 1, lambda r: _c(r, "DESC") == 1 and _c(r, "ABBR") == 1),
    20: (lambda r: _c(r, "NUM") >= 1 and _c(r, "HUM") >= 1,
         lambda r: _c(r, "LOC") >= 1 and _c(r, "ENTY") >= 1 and _c(r, "ABBR") == 1),
}


def brute_force_pairs(qid, rows):
    """rows: iterable of (date, user, text, label)."""
    by = defaultdict(list)
    for d, u, _, lab in rows:
        by[u].append((d, lab))
    out = set()
    for u, v in combinations(sorted(by), 2):
        if qid in SYM:
            ok = SYM[qid](by[u]) and SYM[qid](by[v])
        else:
            fa, fb = ASYM[qid]
            ok = (fa(by[u]) and fb(by[v])) or (fa(by[v]) and fb(by[u]))
        if ok:
            out.add((u, v))
    return out
