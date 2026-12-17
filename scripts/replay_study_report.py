#!/usr/bin/env python3
"""Tables for the offline replay decomposition study. Reads results_offline/replay_study.json only.
    python scripts/replay_study_report.py > results_offline/replay_study_tables.md
"""
import json, sys
from pathlib import Path
from statistics import mean, median

R = json.loads(Path(sys.argv[1] if len(sys.argv) > 1 else "results_offline/replay_study.json").read_text())
C = R["contexts"]
LENS = list(C)
QIDS = list(next(iter(C.values()))["queries"])
GRID = [k / 100 for k in range(101)]
POLS = ["random", "confidence", "static_only_fb", "static_fb", "dynamic_only_fb", "dynamic_fb",
        "static_stop", "dynamic_stop", "dynamic_only_stop"]
cells = [(n, q) for n in LENS for q in QIDS]
E = lambda n, q: C[n]["queries"][q]
P = lambda n, q, p: E(n, q)["policies"][p]


def m(x):
    return mean(x)


def metric(n, q, p, key, seed=None):
    v = P(n, q, p)[key]
    return m(v) if seed is None else v[seed]


def out(s=""):
    print(s)


def table(head, rows):
    out("| " + " | ".join(head) + " |")
    out("|" + "|".join("---" for _ in head) + "|")
    for r in rows:
        out("| " + " | ".join(r) + " |")
    out()


def ctx_mean(fn):
    return {n: m([fn(n, q) for q in QIDS]) for n in LENS}


def contrast(fn, label):
    pc = ctx_mean(fn)
    cell = [fn(n, q) for n, q in cells]
    w = sum(v > 1e-12 for v in pc.values()); l = sum(v < -1e-12 for v in pc.values())
    cw = sum(v > 1e-12 for v in cell); cl = sum(v < -1e-12 for v in cell)
    return [label] + [f"{pc[n]:+.4f}" for n in LENS] + [f"{m(list(pc.values())):+.4f}", f"{w}/{l}", f"{cw}/{cl}/{len(cell)-cw-cl}"]


out("# Offline replay decomposition study: tables")
out()
out(f"Status: {R['status']}. Generated from `results_offline/replay_study.json`.")
out("All F1 values are pair-set F1 against gold; budgets are verification counts (fraction of records), not cost.")
out("Context means are means over the 20 queries; the 'overall' column is the mean of the five context means.")
out("Deterministic policies are averaged over 5 label-blind tie-break seeds; random over 10 seeds.")
out()

out("## 1. Contexts and label quality")
head = ["context", "records", "users", "cheap acc", "strong acc", "fixes", "breaks", "swaps", "both wrong, same", "prereg primary reproduced"]
table(head, [[n, str(d["records"]), str(d["users"]), f"{d['cheap_acc']:.3f}", f"{d['strong_acc']:.3f}", str(d["fix"]),
              str(d["break"]), str(d["swap"]), str(d["both_wrong_same"]), f"{d['prereg_primary_reproduced']:+.4f}"]
             for n, d in ((n, C[n]["diag"]) for n in LENS)])

out("## 2. Area under the F1 curve, mean over queries")
for key, lab in (("auc_0_10", "0-10%"), ("auc_0_30", "0-30%"), ("auc_0_100", "0-100%")):
    out(f"### AUC over budgets {lab}")
    table(["policy"] + LENS + ["overall"],
          [[p] + [f"{v:.4f}" for v in ctx_mean(lambda n, q, p=p: metric(n, q, p, key)).values()]
           + [f"{m(list(ctx_mean(lambda n, q, p=p: metric(n, q, p, key)).values())):.4f}"] for p in POLS])

out("## 3. Decomposition at identical verification counts")
out("Every policy below spends exactly the offered budget at every grid point (tested). "
    "Columns: per-context difference; overall mean; context wins/losses; cell wins/losses/ties (100 cells).")
d = lambda a, b, key: (lambda n, q: metric(n, q, a, key) - metric(n, q, b, key))
for key, lab in (("auc_0_10", "0-10%"), ("auc_0_30", "0-30%"), ("auc_0_100", "0-100%")):
    out(f"### {lab}")
    table(["contrast"] + LENS + ["overall", "ctx W/L", "cell W/L/T"], [
        contrast(d("static_fb", "confidence", key), "prioritisation: static_fb - confidence"),
        contrast(d("dynamic_fb", "static_fb", key), "state adaptivity: dynamic_fb - static_fb"),
        contrast(d("dynamic_fb", "confidence", key), "total: dynamic_fb - confidence"),
        contrast(d("static_fb", "static_only_fb", key), "confidence factor (static)"),
        contrast(d("dynamic_fb", "dynamic_only_fb", key), "confidence factor (dynamic)"),
        contrast(d("confidence", "random", key), "confidence - random"),
    ])

out("### Tie-break sensitivity of the AUC 0-30% contrasts (overall mean per tie seed)")
rows = []
for a_, b_, lab in (("static_fb", "confidence", "prioritisation"), ("dynamic_fb", "static_fb", "adaptivity"),
                    ("dynamic_fb", "confidence", "total")):
    per_seed = [m([m([metric(n, q, a_, "auc_0_30", s) - metric(n, q, b_, "auc_0_30", s) for q in QIDS]) for n in LENS])
                for s in range(len(P(LENS[0], QIDS[0], "confidence")["auc_0_30"]))]
    rows.append([lab] + [f"{v:+.4f}" for v in per_seed])
table(["contrast"] + [f"seed {s}" for s in range(len(rows[0]) - 1)], rows)

out("## 4. Mean F1 at fixed verification counts (all 100 cells)")
pts = [0, 1, 2, 5, 10, 20, 30, 50, 100]
table(["policy"] + [f"{k}%" for k in pts],
      [[p] + [f"{m([P(n, q, p)['f1'][k] for n, q in cells]):.4f}" for k in pts] for p in POLS])
out("Per context, F1 at 5% / 10% / 20%:")
table(["policy"] + LENS, [[p] + [" / ".join(f"{m([P(n, q, p)['f1'][k] for q in QIDS]):.3f}" for k in (5, 10, 20)) for n in LENS]
                          for p in ("confidence", "static_fb", "dynamic_fb")])

out("## 5. Mechanism: what static priorities miss (seed 0, first 30% of verifications)")
out("stale = picked when its CURRENT impact was 0; promoted = current impact > 0 but impact at t=0 was 0.")
rows = []
for p in ("confidence", "static_fb", "dynamic_fb", "static_stop", "dynamic_stop"):
    s = [P(n, q, p)["seed0"] for n, q in cells]
    tot = sum(x["picks_to_30pct"] for x in s)
    rows.append([p, str(tot), f"{sum(x['stale_picks_30'] for x in s)/tot:.3f}",
                 f"{sum(x['stale_but_t0_positive_30'] for x in s)}", f"{sum(x['promoted_picks_30'] for x in s)}",
                 f"{sum(x['fixes_30'] for x in s)}", f"{sum(x['breaks_30'] for x in s)}"])
table(["policy", "picks", "stale share", "stale, t0-positive", "promoted", "fixes", "breaks"], rows)
dv = [E(n, q)["first_divergence_static_vs_dynamic"] for n, q in cells]
ov = [E(n, q)["set_overlap_30"] for n, q in cells]
out(f"Static and dynamic sequences (seed 0) are identical through 30% in {sum(x is None for x in dv)} of 100 cells; "
    f"median first divergence where they differ: {median([x for x in dv if x is not None]) if any(x is not None for x in dv) else 'n/a'} picks; "
    f"mean set overlap of the first 30%: {m(ov):.3f}.")
out()
for n in LENS:
    dvn = [E(n, q)["first_divergence_static_vs_dynamic"] for q in QIDS]
    N = C[n]["diag"]["records"]
    out(f"- {n}: identical in {sum(x is None for x in dvn)}/20; divergence points (as % of records): "
        + ", ".join(f"q{q}:{100*x/N:.1f}" for q, x in zip(QIDS, dvn) if x is not None))
out()

out("## 6. Early termination")
rows = []
for p in ("static_stop", "dynamic_stop", "dynamic_only_stop"):
    fr = [P(n, q, p)["stopped_at"][0] / C[n]["diag"]["records"] for n, q in cells]
    gap = [P(n, q, p)["final_f1"][0] - E(n, q)["f1_strong"] for n, q in cells]
    fb = {"static_stop": "static_fb", "dynamic_stop": "dynamic_fb", "dynamic_only_stop": "dynamic_only_fb"}[p]
    a30 = [metric(n, q, p, "auc_0_30") - metric(n, q, fb, "auc_0_30") for n, q in cells]
    rows.append([p, f"{m(fr):.3f}", f"{min(fr):.3f}-{max(fr):.3f}", f"{m(gap):+.4f}", f"{min(gap):+.4f}", f"{max(gap):+.4f}",
                 f"{sum(g < -1e-12 for g in gap)}", f"{sum(g > 1e-12 for g in gap)}", f"{m(a30):+.5f}"])
table(["policy", "mean fraction verified at stop", "range", "F1 at stop - strong-only (mean)", "min", "max",
       "cells worse", "cells better", "AUC0-30 vs fallback"], rows)
out("Per context, dynamic_stop: fraction verified at stop / mean F1 gap vs strong-only:")
table(["context"] + LENS, [["dynamic_stop"] + [f"{m([P(n, q, 'dynamic_stop')['stopped_at'][0] for q in QIDS])/C[n]['diag']['records']:.3f} / "
                                              f"{m([P(n, q, 'dynamic_stop')['final_f1'][0] - E(n, q)['f1_strong'] for q in QIDS]):+.4f}" for n in LENS],
                           ["static_stop"] + [f"{m([P(n, q, 'static_stop')['stopped_at'][0] for q in QIDS])/C[n]['diag']['records']:.3f} / "
                                             f"{m([P(n, q, 'static_stop')['final_f1'][0] - E(n, q)['f1_strong'] for q in QIDS]):+.4f}" for n in LENS]])

out("### Diagnosis of every cell where the stop's answer differs from strong-only (seed 0)")
for p in ("dynamic_stop", "static_stop"):
    out(f"**{p}**")
    rows = []
    for n, q in cells:
        dg = P(n, q, p).get("stop_diagnosis")
        if not dg:
            continue
        u = dg["users_by_category"]; k = dg["residual_kinds"]
        rows.append([n, q, f"{P(n, q, p)['stopped_at'][0] / C[n]['diag']['records']:.2f}",
                     f"{dg['f1_gain_all']:+.4f}", f"{k['fix']}/{k['break']}/{k['swap']}",
                     f"{u['joint_within_user']}", f"{u['masked_single']}", f"{u['no_flag_change']}",
                     f"{dg['f1_gain_joint_only']:+.4f}", f"{dg['f1_gain_masked_only']:+.4f}"])
    table(["context", "query", "verified", "F1 recoverable", "residual fix/break/swap", "users: joint", "users: masked",
           "users: no flag change", "gain joint only", "gain masked only"], rows)

out("## 7. Strong-only deterministic pipeline (verify everything) and verification-induced errors")
out("fix-only = take the strong label only where it is correct (READS GOLD; a ceiling, not a policy).")
rows = []
for n in LENS:
    ch = [E(n, q)["f1_cheap"] for q in QIDS]; st = [E(n, q)["f1_strong"] for q in QIDS]; fo = [E(n, q)["f1_fixonly"] for q in QIDS]
    rows.append([n, f"{m(ch):.4f}", f"{m(st):.4f}", f"{m(fo):.4f}", f"{m(fo)-m(st):.4f}",
                 str(sum(s < c - 1e-12 for s, c in zip(st, ch))), str(sum(f > s + 1e-12 for f, s in zip(fo, st))), f"{min(st):.3f}"])
table(["context", "cheap-only F1", "strong-only F1", "fix-only F1", "loss from strong errors", "queries strong < cheap",
       "queries hurt by breaks", "min strong-only F1"], rows)
out("Strong-only F1 per query (rows) and context (columns); * marks strong-only below cheap-only:")
table(["query"] + LENS, [[str(q)] + [f"{E(n, q)['f1_strong']:.3f}" + ("*" if E(n, q)["f1_strong"] < E(n, q)["f1_cheap"] - 1e-12 else "")
                                     for n in LENS] for q in QIDS])

out("## 8. Quality against effort")
out("Fraction of records verified before F1 first reaches the strong-only F1 (tolerance 0 and 0.01). "
    "'peak > strong' counts cells where some partial budget beats verifying everything.")
rows = []
for p in ("random", "confidence", "static_fb", "dynamic_fb", "dynamic_only_fb"):
    r0, r1, pk = [], [], 0
    for n, q in cells:
        f1 = P(n, q, p)["f1"]; t = E(n, q)["f1_strong"]
        r0.append(next(GRID[k] for k, v in enumerate(f1) if v >= t - 1e-12))
        r1.append(next(GRID[k] for k, v in enumerate(f1) if v >= t - 0.01 - 1e-12))
        pk += max(f1) > t + 1e-12
    rows.append([p, f"{median(r0):.2f}", f"{m(r0):.3f}", f"{median(r1):.2f}", f"{m(r1):.3f}", str(pk),
                 f"{m([max(P(n, q, p)['f1']) - E(n, q)['f1_strong'] for n, q in cells]):+.4f}"])
table(["policy", "median frac (tol 0)", "mean (tol 0)", "median frac (tol 0.01)", "mean (tol 0.01)", "peak > strong (cells)",
       "mean (peak - strong)"], rows)
out("Per context, mean fraction to reach strong-only F1 within 0.01 (confidence / static_fb / dynamic_fb):")
table(["context"] + LENS, [["frac"] + [" / ".join(
    f"{m([next(GRID[k] for k, v in enumerate(P(n, q, p)['f1']) if v >= E(n, q)['f1_strong'] - 0.01 - 1e-12) for q in QIDS]):.3f}"
    for p in ("confidence", "static_fb", "dynamic_fb")) for n in LENS]])
