#!/usr/bin/env python3
"""Run the rule-based route generator and print a readable execution trace.

    python scripts/run_routes.py --toy                                   # 8-record illustrative scenario
    python scripts/run_routes.py --data data --labels labels --len 16384 --query 1 --verify-frac 0.10
    python scripts/run_routes.py --data data --labels labels --compare --lens 8192 16384 32768

Model outputs are cached REAL predictions (labels/<tag>_<len>.jsonl); nothing is called live.
Gold labels are read only here, after a run, to score the final answer.
Cost unit: one cheap-model record = 1; one strong-model record = --strong-cost (an ASSUMED ratio).
"""
import argparse, json, sys
from datetime import date
from pathlib import Path
from statistics import mean
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from oolong_pairs import data, records, queries, oracle, scorer
from oolong_pairs.records import FAIL, LABELS
from oolong_pairs.routes import Workspace, Contract, Costs, run, status
from oolong_pairs.queries import construct_pairs
from oolong_pairs.state import LabelState


# ---------------------------------------------------------------- trace rendering
def fmt_view(v):
    return (f"records {v['records']} | unclassified {v['pending']} | cheap-labelled {v['labelled_cheap']} | "
            f"strong-labelled {v['labelled_strong']} | verified {v['verified']} | summaries {v['summaries']} | "
            f"final pairs {v['final_pairs']} | budget left {v['budget_left']:g}")


def print_step(s, out, show_notes=True):
    out(f"\n--- step {s.t} " + "-" * 60)
    out(f"  sees      : {fmt_view(s.view)}")
    if s.candidates:
        out(f"  generates : {len(s.candidates)} candidate route(s), in preference order")
        for n, r in enumerate(s.candidates, 1):
            out(f"     #{n} [{r.rule}] {r.short()}")
            out(f"          scope  : {scope_text(r)}")
            out(f"          limits : {', '.join(f'{k}={v:g}' for k, v in r.L)}")
            out(f"          why    : {r.reason}")
    else:
        out("  generates : nothing")
    if show_notes:
        for n in s.notes:
            out(f"     (not generated) {n}")
    if s.chosen is None:
        out(f"  STOP      : {s.why}")
    else:
        out(f"  selects   : {s.chosen.short()}")
        out(f"              because {s.why}")
        out(f"  changes   : {s.effect}")


def scope_text(r):
    if not r.sigma:
        return "whole workspace"
    kind = "users" if r.g == "AggregateUsers" else "records"
    ids = ", ".join(str(i) for i in r.sigma[:8]) + (" ..." if len(r.sigma) > 8 else "")
    return f"{kind} [{ids}]"


def print_trace(trace, out, full=False):
    """Full detail, or with runs of look-alike steps collapsed (first of each run shown in full)."""
    key = lambda s: None if s.chosen is None else (s.chosen.g, s.chosen.theta, tuple(c.g for c in s.candidates))
    i = 0
    while i < len(trace):
        j = i
        while j + 1 < len(trace) and key(trace[j + 1]) == key(trace[i]) and key(trace[i]) is not None:
            j += 1
        print_step(trace[i], out)
        if j > i and not full:
            n = j - i
            out(f"\n    ... {n} more step(s) of the same shape ({trace[i].chosen.g}, steps {i + 1}-{j}); "
                f"after them: {fmt_view(trace[j + 1].view) if j + 1 < len(trace) else ''}")
            i = j + 1
        else:
            i += 1


def score(ws, users, dates, gold):
    ge = oracle.gold_eligibility(ws.q, users, dates, gold, ws.sem)
    gold_pairs = construct_pairs(ge)
    return scorer.prf(ws.pairs if ws.pairs is not None else set(), gold_pairs), gold_pairs


# ---------------------------------------------------------------- scenarios
def toy():
    """Illustrative only. Query: 'all pairs where both users asked at least one location question'."""
    q = queries.Query(99, queries._any("LOC"))
    rows = [  # user, question, gold, cheap label, cheap confidence
        (1, "Where is the Eiffel Tower located ?",        "LOC",  "LOC",  0.96),
        (1, "Where is Machu Picchu ?",                    "LOC",  "ENTY", 0.55),   # wrong, but cannot change the answer
        (2, "Who wrote Hamlet ?",                         "HUM",  "HUM",  0.94),
        (2, "Which city contains the Colosseum ?",        "LOC",  "ENTY", 0.70),   # wrong, and it matters
        (3, "Where is Petra ?",                           "LOC",  "LOC",  0.91),
        (3, "How tall is Mount Everest ?",                "NUM",  "NUM",  0.97),
        (4, "What does NASA stand for ?",                 "ABBR", "ABBR", 0.99),
        (4, "Where did the expression OK come from ?",    "DESC", "LOC",  0.60),   # wrong, and it matters
    ]
    users = [r[0] for r in rows]; dates = [date(2023, 1, 1)] * len(rows); texts = [r[1] for r in rows]
    gold = [r[2] for r in rows]
    cache = {"cheap": ([r[3] for r in rows], [r[4] for r in rows]), "strong": (gold, [0.99] * len(rows))}
    return q, users, dates, texts, gold, cache, rows


def load_real(d, labels_dir, n, cheap_tag, strong_tag):
    ctx = data.load_context(d, n)
    lab = records.parse_context(ctx["text_with_labels"], with_labels=True)     # gold: scoring only
    users, dates, texts, gold = [r.user for r in lab], [r.date for r in lab], [r.text for r in lab], [r.gold for r in lab]
    cache = {}
    for name, tag in (("cheap", cheap_tag), ("strong", strong_tag)):
        rows = {}
        for line in open(Path(labels_dir) / f"{tag}_{n}.jsonl", encoding="utf-8"):
            r = json.loads(line); rows[r["idx"]] = r
        assert len(rows) == len(lab), "classification pass incomplete"
        labs = [rows[i]["label"] if rows[i]["label"] in LABELS else FAIL for i in range(len(lab))]
        cache[name] = (labs, [rows[i]["confidence"] if labs[i] != FAIL else 0.0 for i in range(len(lab))])
    return users, dates, texts, gold, cache


# ---------------------------------------------------------------- fixed-plan baselines
def fixed_plan_f1(q, users, dates, labels, gold, sem):
    ge = oracle.gold_eligibility(q, users, dates, gold, sem)
    return scorer.prf(construct_pairs(LabelState(q, users, dates, labels, sem).elig), construct_pairs(ge))[2]


def cascade_labels(cache, n_verify):
    """Confidence cascade: cheap labels everywhere, then the n_verify least-confident re-checked by the strong model."""
    (cl, cc), (sl, _) = cache["cheap"], cache["strong"]
    order = sorted(range(len(cl)), key=lambda i: (cc[i], i))[:n_verify]
    out = list(cl)
    for i in order:
        if sl[i] != FAIL:
            out[i] = sl[i]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--toy", action="store_true"); ap.add_argument("--compare", action="store_true")
    ap.add_argument("--data", default="data"); ap.add_argument("--labels", default="labels")
    ap.add_argument("--cheap", default="cheap"); ap.add_argument("--strong", default="strong")
    ap.add_argument("--len", type=int, default=16384); ap.add_argument("--lens", type=int, nargs="*")
    ap.add_argument("--query", type=int, default=1)
    ap.add_argument("--verify-frac", type=float, default=0.10, help="budget = cheap pass + this fraction of records at strong cost")
    ap.add_argument("--budget", type=float, help="explicit budget in cost units (overrides --verify-frac)")
    ap.add_argument("--strong-cost", type=float, default=10.0); ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--classify-batch", type=int, default=25); ap.add_argument("--verify-batch", type=int, default=5)
    ap.add_argument("--full", action="store_true", help="do not collapse repeated steps"); ap.add_argument("--out")
    a = ap.parse_args()
    costs = Costs(1.0, a.strong_cost)
    lines = []
    def out(s=""):
        print(s); lines.append(s)

    if a.toy:
        q, users, dates, texts, gold, cache, rows = toy()
        costs = Costs(1.0, 5.0)
        out("TOY SCENARIO (illustrative, not benchmark data)")
        out("Query: all pairs of users who each asked at least one LOCATION question.")
        out("Cost: cheap model 1 per record, strong model 5 per record.\n")
        out(" id user  cheap  conf  question")
        for i, r in enumerate(rows):
            out(f"  {i}   U{r[0]}   {r[3]:<5} {r[4]:.2f}  {r[1]}")
        for title, budget in (("A. Tight budget: 8 cheap labels + 2 strong re-checks (budget 18)", 18.0),
                              ("B. Generous budget (budget 100)", 100.0)):
            out("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)
            ws = Workspace(q, users, dates, texts)
            trace = run(ws, Contract(budget), cache, costs, a.k, classify_batch=8, verify_batch=1)
            print_trace(trace, out, full=budget < 50)
            (p, r, f), gp = score(ws, users, dates, gold)
            out(f"\n  RESULT   : {status(ws)}; answer {sorted(ws.pairs)}; gold {sorted(gp)}")
            out(f"             pair-F1 {f:.3f} | spent {ws.spent:g} of {budget:g} | strong re-checks {ws.calls['strong']} | steps {ws.steps}")
            n_v = int((budget - len(rows)) // costs.strong)
            cl = cascade_labels(cache, min(n_v, len(rows)))
            out(f"  COMPARE  : confidence-only cascade with the same budget ({min(n_v, len(rows))} re-checks): "
                f"pair-F1 {fixed_plan_f1(q, users, dates, cl, gold, Semantics_()):.3f}; "
                f"cheap labels only: {fixed_plan_f1(q, users, dates, cache['cheap'][0], gold, Semantics_()):.3f}")
    elif a.compare:
        d = Path(a.data); lens = a.lens or [a.len]
        sem = queries.Semantics()
        fracs = (0.05, 0.10, 0.30, 1.00)
        out(f"Mean over the 20 official queries. Cost unit: cheap record = 1, strong record = {a.strong_cost:g} (assumed ratio).")
        out("Budget = one cheap pass + f x N strong re-checks. 'used' = cost actually spent.\n")
        for n in lens:
            users, dates, texts, gold, cache = load_real(d, a.labels, n, a.cheap, a.strong)
            N = len(users)
            f_cheap = mean(fixed_plan_f1(q, users, dates, cache["cheap"][0], gold, sem) for q in queries.QUERIES.values())
            strong_lab = [s if s != FAIL else c for s, c in zip(cache["strong"][0], cache["cheap"][0])]
            f_strong = mean(fixed_plan_f1(q, users, dates, strong_lab, gold, sem) for q in queries.QUERIES.values())
            out(f"context {n}: {N} records, {len(set(users))} users")
            out(f"  fixed plan, cheap model on everything : F1 {f_cheap:.3f}  cost {N:g}")
            out(f"  fixed plan, strong model on everything: F1 {f_strong:.3f}  cost {N * a.strong_cost:g}")
            out("     f   budget | confidence cascade (fixed plan) | rule-based generator loop")
            out("                |   F1     used  strong re-checks |   F1     used  strong re-checks  aggregations (users)")
            for f in fracs:
                n_v = int(round(f * N)); B = N + n_v * a.strong_cost
                fc = mean(fixed_plan_f1(q, users, dates, cascade_labels(cache, n_v), gold, sem) for q in queries.QUERIES.values())
                fg, used, sc, ag, agu = [], [], [], [], []
                for q in queries.QUERIES.values():
                    ws = Workspace(q, users, dates, texts, sem)
                    tr = run(ws, Contract(B), cache, costs, a.k, a.classify_batch, a.verify_batch)
                    assert ws.pairs is not None
                    fg.append(score(ws, users, dates, gold)[0][2]); used.append(ws.spent); sc.append(ws.calls["strong"])
                    aggs = [s for s in tr if s.chosen is not None and s.chosen.g == "AggregateUsers"]
                    ag.append(len(aggs)); agu.append(sum(len(s.chosen.sigma) or len(set(users)) for s in aggs))
                out(f"  {f:4.2f} {B:8g} | {fc:.3f} {B:8g} {n_v:8d}         | {mean(fg):.3f} {mean(used):8.0f} {mean(sc):8.1f}"
                    f"          {mean(ag):5.1f} ({mean(agu):.0f})")
            out("")
    else:
        d = Path(a.data); q = queries.QUERIES[a.query]
        users, dates, texts, gold, cache = load_real(d, a.labels, a.len, a.cheap, a.strong)
        N = len(users); budget = a.budget if a.budget is not None else N + round(a.verify_frac * N) * a.strong_cost
        out(f"REAL CONTEXT: OOLONG-Pairs trec_coarse, context length {a.len} ({N} records, {len(set(users))} users)")
        out(f"Official query {a.query}; model outputs are cached real predictions.")
        out(f"Contract: budget {budget:g} cost units (cheap record = 1, strong record = {a.strong_cost:g}, assumed ratio).")
        ws = Workspace(q, users, dates, texts)
        trace = run(ws, Contract(budget), cache, costs, a.k, a.classify_batch, a.verify_batch)
        print_trace(trace, out, a.full)
        (p, r, f), gp = score(ws, users, dates, gold)
        out(f"\n  RESULT   : {status(ws)}; {len(ws.pairs or ())} pairs emitted, {len(gp)} gold pairs; "
            f"precision {p:.3f} recall {r:.3f} pair-F1 {f:.3f}")
        out(f"             spent {ws.spent:g} of {budget:g} | cheap records {ws.calls['cheap']} | strong re-checks {ws.calls['strong']} | steps {ws.steps}")
        n_v = min(N, int((budget - N) // a.strong_cost))
        out(f"  COMPARE  : cheap labels only F1 {fixed_plan_f1(q, users, dates, cache['cheap'][0], gold, ws.sem):.3f}; "
            f"confidence cascade with the same budget ({n_v} re-checks) F1 "
            f"{fixed_plan_f1(q, users, dates, cascade_labels(cache, n_v), gold, ws.sem):.3f}")
    if a.out:
        Path(a.out).write_text("\n".join(lines) + "\n", encoding="utf-8")


def Semantics_():
    return queries.Semantics()


if __name__ == "__main__":
    main()
