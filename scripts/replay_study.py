#!/usr/bin/env python3
"""Offline replay decomposition study (item 1, December 2026). EXPLORATORY, NOT PREREGISTERED.

Uses only cached labels (cheap and strong passes already paid for) and the five cached contexts.
Makes no API calls. Does not touch the frozen harness, `replay.py`, or any earlier result file.
All five contexts have been examined before (two were preregistered holdouts, now used), so
nothing here is held-out evidence.

    python scripts/replay_study.py --out results_offline/replay_study.json

What it computes, per (context, query):
  * curves on a dense verification-count grid (0..100% in 1% steps) for every policy in
    oolong_pairs.replay_ext, with 5 tie-break seeds for deterministic policies and 10 for random;
  * reference points: cheap-only, strong-only (verify everything), and a gold-filtered ceiling
    ("fix-only": take the strong label only where it is correct) - the ceiling READS GOLD and is
    a diagnostic, not a policy;
  * mechanism logs: stale picks of static policies, promoted picks of dynamic ones, breaks
    introduced by verification;
  * a diagnosis of every case where the impact stop leaves the answer different from strong-only.
Gold is read in THIS script only, to score and to diagnose; policies never see it.
"""
import argparse, json, sys
from pathlib import Path
from statistics import mean, median, pstdev
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from oolong_pairs import data, records, queries, oracle, replay, replay_ext
from oolong_pairs.records import FAIL
from oolong_pairs.state import LabelState, pair_stats, f1_from_counts
from scripts.run_replay import load_labels

DENSE = tuple(k / 100 for k in range(101))
DET = [p for p in replay_ext.POLICIES if p != "random"]
FB = ["confidence", "static_only_fb", "static_fb", "dynamic_only_fb", "dynamic_fb"]   # spend exactly the budget


def f1_of(state, ge):
    return f1_from_counts(*pair_stats(state.elig, ge))


def auc(curve_f1, hi):
    return replay.trapz_auc(list(DENSE), curve_f1, hi)


def first_reach(f1, target, tol):
    for k, v in enumerate(f1):
        if v >= target - tol - 1e-12:
            return DENSE[k]
    return None


def diagnose_stop(q, users, dates, cheap, strong, gold, ge, stop_state, sem):
    """Why does the stop leave the answer different from strong-only? Uses gold for diagnosis only."""
    S = stop_state
    verified_like = S.labels
    resid = [i for i in range(len(cheap)) if strong[i] != FAIL and strong[i] != verified_like[i]]
    kinds = {"fix": 0, "break": 0, "swap": 0}
    for i in resid:
        kinds["fix" if strong[i] == gold[i] else "break" if verified_like[i] == gold[i] else "swap"] += 1
    by_user = {}
    for i in resid:
        by_user.setdefault(users[i], []).append(i)
    cat = {"no_flag_change": [], "joint_within_user": [], "masked_single": []}
    for u, idx in by_user.items():
        cur = S.elig[u]
        # apply all of u's residual changes on a scratch copy of u's labels
        saved = {i: S.labels[i] for i in idx}
        for i in idx:
            S.labels[i] = strong[i]
        after = S._elig_user(u)
        for i, l in saved.items():
            S.labels[i] = l
        single = any(S._elig_user(u, (i, strong[i])) != cur for i in idx)
        if after == cur and not single:
            cat["no_flag_change"].append(u)
        elif single:
            cat["masked_single"].append(u)
        else:
            cat["joint_within_user"].append(u)

    def f1_applying(us):
        T = LabelState(q, users, dates, verified_like, sem)
        for u in us:
            for i in by_user[u]:
                T.set_label(i, strong[i])
        return f1_of(T, ge)

    base = f1_of(S, ge)
    return {"residual_changes": len(resid), "residual_kinds": kinds,
            "users_with_changes": len(by_user),
            "users_by_category": {k: len(v) for k, v in cat.items()},
            "f1_at_stop": base,
            "f1_gain_joint_only": f1_applying(cat["joint_within_user"]) - base,
            "f1_gain_masked_only": f1_applying(cat["masked_single"]) - base,
            "f1_gain_all": f1_applying(list(by_user)) - base}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data"); ap.add_argument("--labels", default="labels")
    ap.add_argument("--lens", type=int, nargs="*", default=[8192, 16384, 32768, 65536, 131072])
    ap.add_argument("--tie-seeds", type=int, default=5); ap.add_argument("--random-seeds", type=int, default=10)
    ap.add_argument("--out", default="results_offline/replay_study.json")
    a = ap.parse_args()
    sem = queries.Semantics(True, True)
    res = {"config": vars(a), "status": "EXPLORATORY offline replay; not preregistered; all contexts previously examined",
           "contexts": {}}
    for n in a.lens:
        ctx = data.load_context(Path(a.data), n)
        lab = records.parse_context(ctx["text_with_labels"], with_labels=True)
        users, dates, gold = [r.user for r in lab], [r.date for r in lab], [r.gold for r in lab]
        cheap, conf, _ = load_labels(Path(a.labels) / f"cheap_{n}.jsonl", len(lab))
        strong, _, _ = load_labels(Path(a.labels) / f"strong_{n}.jsonl", len(lab))
        N = len(lab)
        fixonly = [s if s == g else c for c, s, g in zip(cheap, strong, gold)]
        rec = {"records": N, "users": len(set(users)),
               "cheap_acc": mean(c == g for c, g in zip(cheap, gold)),
               "strong_acc": mean(s == g for s, g in zip(strong, gold)),
               "fix": sum(c != g and s == g for c, s, g in zip(cheap, strong, gold)),
               "break": sum(c == g and s != g for c, s, g in zip(cheap, strong, gold)),
               "swap": sum(c != g and s != g and c != s for c, s, g in zip(cheap, strong, gold)),
               "both_wrong_same": sum(c != g and c == s for c, s, g in zip(cheap, strong, gold)),
               "cheap_fail": sum(c == FAIL for c in cheap), "strong_fail": sum(s == FAIL for s in strong)}
        Q = {}
        for qid, q in queries.QUERIES.items():
            ge = oracle.gold_eligibility(q, users, dates, gold, sem)
            fresh = lambda: LabelState(q, users, dates, cheap, sem)
            e = {"gold_pairs": pair_stats(ge, ge)[1],
                 "f1_cheap": f1_of(fresh(), ge),
                 "f1_strong": f1_of(LabelState(q, users, dates, [s if s != FAIL else c for c, s in zip(cheap, strong)], sem), ge),
                 "f1_fixonly": f1_of(LabelState(q, users, dates, fixonly, sem), ge),
                 "policies": {}}
            for pol in replay_ext.POLICIES:
                seeds = range(a.random_seeds) if pol == "random" else range(a.tie_seeds)
                runs = []
                for s in seeds:
                    st = fresh()
                    c = replay_ext.run_ext(pol, st, conf, strong, ge, DENSE, seed=s)
                    runs.append((c, st))
                f1 = [mean(c.f1[k] for c, _ in runs) for k in range(len(DENSE))]
                c0, st0 = runs[0]
                p = {"f1": f1,
                     "auc_0_10": [auc(c.f1, 0.10) for c, _ in runs],
                     "auc_0_30": [auc(c.f1, 0.30) for c, _ in runs],
                     "auc_0_100": [auc(c.f1, 1.0) for c, _ in runs],
                     "stopped_at": [c.stopped_at for c, _ in runs],
                     "final_f1": [c.f1[-1] for c, _ in runs]}
                if pol != "random":
                    picks = c0.picks
                    lim = int(round(0.30 * N))
                    head = picks[:lim]
                    p["seed0"] = {
                        "picks_to_30pct": len(head),
                        "stale_picks_30": sum(x.w_now == 0 for x in head),
                        "stale_but_t0_positive_30": sum(x.w_now == 0 and x.w0 > 0 for x in head),
                        "promoted_picks_30": sum(x.w_now > 0 and x.w0 == 0 for x in head),
                        "breaks_30": sum(cheap[x.idx] == gold[x.idx] and strong[x.idx] != gold[x.idx] for x in head),
                        "fixes_30": sum(cheap[x.idx] != gold[x.idx] and strong[x.idx] == gold[x.idx] for x in head),
                        "order": [x.idx for x in picks[:lim]]}
                    if pol in ("dynamic_stop", "static_stop") and c0.stopped_at is not None:
                        if abs(c0.f1[-1] - e["f1_strong"]) > 1e-12:
                            p["stop_diagnosis"] = diagnose_stop(q, users, dates, cheap, strong, gold, ge, st0, sem)
                e["policies"][pol] = p
            # where do static and dynamic sequences first diverge (seed 0)?
            so, do = e["policies"]["static_fb"]["seed0"]["order"], e["policies"]["dynamic_fb"]["seed0"]["order"]
            e["first_divergence_static_vs_dynamic"] = next((k for k, (x, y) in enumerate(zip(so, do)) if x != y), None)
            e["set_overlap_30"] = len(set(so) & set(do)) / max(1, len(so))
            Q[qid] = e
        # preregistered-grid reproduction (replay.py, seed 0) for the primary contrast
        rep = []
        for qid, q in queries.QUERIES.items():
            ge = oracle.gold_eligibility(q, users, dates, gold, sem)
            fr = lambda: LabelState(q, users, dates, cheap, sem)
            ifb = replay.run_policy("impact_fb", fr(), conf, strong, ge).auc(0.30)
            cf = replay.run_policy("confidence", fr(), conf, strong, ge).auc(0.30)
            rep.append(ifb - cf)
        rec["prereg_primary_reproduced"] = mean(rep)
        res["contexts"][n] = {"diag": rec, "queries": Q}
        print(f"len={n} N={N} users={rec['users']} cheap_acc={rec['cheap_acc']:.3f} strong_acc={rec['strong_acc']:.3f} "
              f"fix/break/swap/same={rec['fix']}/{rec['break']}/{rec['swap']}/{rec['both_wrong_same']} "
              f"prereg primary (reproduced) {mean(rep):+.4f}", flush=True)
    for c in res["contexts"].values():
        for e in c["queries"].values():
            for p in e["policies"].values():
                p.get("seed0", {}).pop("order", None)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1, default=str))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
