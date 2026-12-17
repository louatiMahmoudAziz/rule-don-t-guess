#!/usr/bin/env python3
"""Replay pilot: impact-aware vs confidence-only vs random verification at equal
verification-COUNT budgets (records re-labelled). Counts are not API cost; a token-based
cost ESTIMATE from logged usage is printed separately in real-label mode.

Real classifications:
    python scripts/run_replay.py --data data --labels labels --cheap cheap --strong strong
Headroom analysis with SIMULATED classifiers (gold + controlled noise; needs no model calls):
    python scripts/run_replay.py --data data --simulate --cheap-err 0.15 --strong-err 0.05 --auroc 0.75 --shared 0.5

Gold labels are used here only to (a) score and (b) drive the explicitly simulated classifiers.
"""
import argparse, json, sys
from pathlib import Path
from statistics import mean
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from oolong_pairs import data, records, queries, oracle, replay, stats
from oolong_pairs.records import FAIL, LABELS
from oolong_pairs.state import LabelState, pair_stats, f1_from_counts


def load_labels(path, n):
    """Returns (labels, confidences, rows). A record without a schema-valid label is FAIL with
    confidence 0 - never mapped to a real category."""
    rows = {}
    for line in open(path):
        r = json.loads(line); rows[r["idx"]] = r
    missing = [i for i in range(n) if i not in rows]
    if missing or len(rows) != n:
        raise SystemExit(f"{path}: classification pass incomplete ({len(missing)} of {n} records missing); rerun classify.py")
    labels = [rows[i]["label"] if rows[i]["label"] in LABELS else FAIL for i in range(n)]
    conf = [rows[i]["confidence"] if labels[i] != FAIL else 0.0 for i in range(n)]
    return labels, conf, rows


# ---- preregistered analysis (see PREREGISTRATION.md) -------------------------------------
PRIMARY = ("auc_0_30", "impact_fb", "confidence")
SECONDARY = [("auc_0_30", "impact", "confidence"), ("auc_0_30", "impact_only", "confidence"),
             ("auc_0_30", "random", "confidence"), ("auc_0_100", "impact_fb", "confidence"),
             ("auc_0_100", "impact", "confidence"), ("auc_0_100", "impact_only", "confidence"),
             ("auc_0_100", "random", "confidence")]


def token_usage(rows):
    """Logged usage of one full pass. Each API-call group is counted once, keyed by `call_id`,
    which is unique across resumed runs; its token counts already sum all attempts."""
    seen, tin, tout, lat, n_api = set(), 0, 0, 0.0, 0
    for r in rows.values():
        if "call_id" not in r:
            raise SystemExit("label file has no call_id (written by an older classify.py); regenerate it")
        if r["call_id"] not in seen:
            seen.add(r["call_id"]); tin += r["batch_in_tok"]; tout += r["batch_out_tok"]
            lat += r["batch_latency_s"]; n_api += r.get("attempts", 1)
    return {"batches": len(seen), "api_calls": n_api, "in_tok": tin, "out_tok": tout, "sum_latency_s": round(lat, 1),
            "failed_records": sum(r["label"] not in LABELS for r in rows.values())}


def main():
    usage = {}
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data"); ap.add_argument("--labels", default="labels")
    ap.add_argument("--cheap", default="cheap"); ap.add_argument("--strong", default="strong")
    ap.add_argument("--lens", type=int, nargs="*"); ap.add_argument("--out", default="replay_results.json")
    ap.add_argument("--strict-dates", type=int, default=1); ap.add_argument("--vacuous-ok", type=int, default=1)
    ap.add_argument("--random-seeds", type=int, default=10)
    ap.add_argument("--independence-supported", action="store_true",
                    help="set ONLY after scripts/check_overlap.py supports treating contexts as independent; "
                         "enables context-level confidence intervals and p-values")
    ap.add_argument("--simulate", action="store_true")
    ap.add_argument("--cheap-err", type=float, default=0.15); ap.add_argument("--strong-err", type=float, default=0.05)
    ap.add_argument("--auroc", type=float, default=0.75); ap.add_argument("--shared", type=float, default=0.5)
    a = ap.parse_args(); d = Path(a.data)
    sem = queries.Semantics(bool(a.strict_dates), bool(a.vacuous_ok))
    lens = a.lens or data.available_lengths(d)
    res = {"config": vars(a), "contexts": {}}
    for n in lens:
        ctx = data.load_context(d, n)
        lab = records.parse_context(ctx["text_with_labels"], with_labels=True)
        users, dates, gold = [r.user for r in lab], [r.date for r in lab], [r.gold for r in lab]
        if a.simulate:
            cheap, conf, strong = oracle.simulate_classifiers(gold, a.cheap_err, a.strong_err, a.auroc, a.shared, seed=n)
        else:
            cheap, conf, crow = load_labels(Path(a.labels) / f"{a.cheap}_{n}.jsonl", len(lab))
            strong, _, srow = load_labels(Path(a.labels) / f"{a.strong}_{n}.jsonl", len(lab))
            usage[n] = {t: token_usage(r) for t, r in (("cheap", crow), ("strong", srow))}
        # failures count as errors here (FAIL != any gold label) and are also reported separately
        cw = [c != g for c, g in zip(cheap, gold)]; sw = [s != g for s, g in zip(strong, gold)]
        diag = {"records": len(lab), "users": len(set(users)),
                "cheap_acc": 1 - mean(cw), "strong_acc": 1 - mean(sw),
                "strong_wrong_given_cheap_wrong": (sum(x and y for x, y in zip(cw, sw)) / max(1, sum(cw))),
                "conf_auroc_for_errors": oracle.auroc_errors(conf, cw),
                "cheap_failures": sum(c == FAIL for c in cheap), "strong_failures": sum(x == FAIL for x in strong)}
        per_q = {}
        for qid, q in queries.QUERIES.items():
            ge = oracle.gold_eligibility(q, users, dates, gold, sem)
            fresh = lambda: LabelState(q, users, dates, cheap, sem)
            st0 = fresh()
            zero_w = mean(st0.impact(i) == 0 for i in range(len(cheap)))
            entry = {"gold_pairs": pair_stats(ge, ge)[1], "frac_records_zero_impact": zero_w, "curves": {}}
            for pol in replay.POLICIES:
                seeds = range(a.random_seeds) if pol == "random" else [0]
                cs = [replay.run_policy(pol, fresh(), conf, strong, ge, seed=s) for s in seeds]
                entry["curves"][pol] = {"f1": [mean(c.f1[k] for c in cs) for k in range(len(cs[0].f1))],
                                        "spent": [mean(c.spent[k] for c in cs) for k in range(len(cs[0].f1))],
                                        "grid_mean": mean(c.grid_mean() for c in cs),
                                        "auc_0_30": mean(c.auc(0.30) for c in cs),
                                        "auc_0_100": mean(c.auc(1.0) for c in cs)}
            per_q[qid] = entry
        res["contexts"][n] = {"diag": diag, "queries": per_q}
        print(f"len={n}: {diag}")

    grid = replay.DEFAULT_GRID
    C = list(res["contexts"].values())
    cm = lambda f: mean(mean(f(c["queries"][q]) for q in c["queries"]) for c in C)   # queries, then contexts
    print("\nMean pair-F1 at each verification-count budget (fraction of records re-labelled; NOT API cost)")
    print("policy       " + " ".join(f"{g:>6.2f}" for g in grid) + "   AUC 0-30%  AUC 0-100%")
    for pol in replay.POLICIES:
        row = [cm(lambda e: e["curves"][pol]["f1"][k]) for k in range(len(grid))]
        print(f"{pol:<12} " + " ".join(f"{x:6.3f}" for x in row) + "   " +
              "      ".join(f"{cm(lambda e: e['curves'][pol][m]):6.3f}" for m in ("auc_0_30", "auc_0_100")))
    print("  AUC = normalised trapezoidal area under F1 vs budget fraction.")
    print("\nVerifications actually executed at each budget, summed over contexts (mean over queries)")
    for pol in replay.POLICIES:
        row = [sum(mean(c["queries"][q]["curves"][pol]["spent"][k] for q in c["queries"]) for c in C) for k in range(len(grid))]
        print(f"{pol:<12} " + " ".join(f"{x:6.0f}" for x in row))

    # heuristic stopping rule: what it saves and what it costs
    n_rec = {k: c["diag"]["records"] for k, c in res["contexts"].items()}
    stop_frac = mean(mean(c["queries"][q]["curves"]["impact"]["spent"][-1] / n_rec[k] for q in c["queries"])
                     for k, c in res["contexts"].items())
    gap = [e["curves"]["impact_fb"]["f1"][-1] - e["curves"]["impact"]["f1"][-1] for c in C for e in c["queries"].values()]
    res["stopping_rule"] = {"mean_fraction_verified_at_stop": stop_frac, "mean_f1_left_unrecovered": mean(gap),
                            "max_f1_left_unrecovered": max(gap), "share_of_runs_with_loss": mean(g > 1e-12 for g in gap)}
    print(f"\nImpact stopping rule (heuristic, single-record sensitivity): stops after {stop_frac:.1%} of records on average;"
          f"\n  F1 still recoverable by verifying the rest: mean {mean(gap):.4f}, max {max(gap):.4f},"
          f" non-zero in {mean(g > 1e-12 for g in gap):.0%} of (context, query) runs.")

    if usage:
        res["token_usage"] = usage
        print("\nLogged token usage of the two full passes (estimate basis; not invoiced cost):")
        for n, u in usage.items():
            print(f"  len={n}: " + "; ".join(f"{t}: {v['api_calls']} API calls in {v['batches']} batches, {v['in_tok']} in / {v['out_tok']} out tok, "
                                             f"{v['failed_records']} failed records" for t, v in u.items()))
        print("  Replay verification reuses batched strong labels, so per-record verification cost and all"
              " latency figures are estimates; targeted calls would have different batching.")

    def contrast(metric, t, b):
        diffs = [mean(c["queries"][q]["curves"][t][metric] - c["queries"][q]["curves"][b][metric] for q in c["queries"]) for c in C]
        out = {"metric": metric, "treatment": t, "baseline": b, "per_context_diff": dict(zip(res["contexts"], diffs)),
               "mean_diff": mean(diffs), "wins": sum(d > 0 for d in diffs), "losses": sum(d < 0 for d in diffs),
               "n_contexts": len(diffs)}
        line = (f"  {t} - {b} [{metric}]: mean={out['mean_diff']:+.4f} wins/losses={out['wins']}/{out['losses']} "
                f"n={len(diffs)}  per-context: " + " ".join(f"{d:+.3f}" for d in diffs))
        if a.independence_supported:
            s_ = stats.paired_summary(diffs)
            out.update(ci95=s_["ci95"], p_signflip=s_["p_signflip"], min_attainable_p=s_["min_attainable_p"])
            line += (f"\n      CI95=({s_['ci95'][0]:+.4f},{s_['ci95'][1]:+.4f}) p={s_['p_signflip']:.3f} "
                     f"(min attainable {s_['min_attainable_p']:.3f})")
        print(line)
        return out

    print("\nPaired differences, one value per context (mean over the 20 queries).")
    if not a.independence_supported:
        print("  Confidence intervals and p-values are WITHHELD: context independence has not been established."
              "\n  Run scripts/check_overlap.py; pass --independence-supported only if it supports independence.")
    print(" PRIMARY (preregistered):")
    res["primary"] = contrast(*PRIMARY)
    print(" SECONDARY / ablations (descriptive; no multiplicity correction):")
    res["secondary"] = [contrast(*c_) for c_ in SECONDARY]
    Path(a.out).write_text(json.dumps(res, indent=1, default=str))
    print("\nwrote", a.out)


if __name__ == "__main__":
    main()
