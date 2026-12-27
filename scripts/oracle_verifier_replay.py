#!/usr/bin/env python3
"""CPU-only exploratory diagnostic: real cached vs perfect label replacements.

Run from the repository root:
    python -m scripts.oracle_verifier_replay --data ../data \
        --experiments ../experiments --out ../experiments/oracle-replay-new

The oracle reveals gold only for selected records. Selection uses the current
predictions and original cheap confidence, never gold eligibility or future
answers. Static/confidence/random reveal the same IDs in both scenarios.
Adaptive uses each scenario's updated state and can select different IDs.
Budgets are counts, not token costs. Full-pass predictions are proxies for
targeted verifier responses. The result is exploratory, not a new holdout.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from e1 import benchmark
from e6 import panel
from oolong_pairs import data, queries, records
from oolong_pairs.replay import DEFAULT_GRID, trapz_auc
from oolong_pairs.state import LabelState, pair_stats, f1_from_counts

POLICIES = ("random", "confidence", "static-impact", "adaptive-impact")
SEM = benchmark.SEMANTICS
GRID = DEFAULT_GRID

def require(condition, message):
    if not condition:
        raise ValueError(message)

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def e1_rows(exp, tag, model, rep, seed):
    folder = exp / f"e1-{tag}-16k-82b4305"
    p = read(folder / "protocol.json")
    protocol = p["protocol"]
    require(benchmark.digest(protocol) == p["run_id"], "Bad E1 protocol hash")
    require(
        protocol["settings"]["model"].lower() == model.lower()
        and protocol["context_sha256"] == benchmark.CONTEXT_SHA
        and protocol["official_pairs_sha256"] == benchmark.PAIRS_SHA,
        f"Wrong E1 model or data: {folder}",
    )
    root = folder / f"rep-{rep:02d}"
    rows = jsonl(root / "labels.jsonl")
    scores = read(root / "scores.json")
    require(
        scores["run_id"] == p["run_id"]
        and scores["labels_sha256"] == benchmark.digest(rows)
        and all(r["seed"] == seed for r in rows),
        f"E1 label identity mismatch: {root}",
    )
    return rows, {"file": str(root / "labels.jsonl"), "labels_sha256": scores["labels_sha256"]}

def e6_rows(exp, tag, job, model):
    root = exp / f"e6-{tag}-{job}"
    cache = read(root / "cache.json")
    p = cache["protocol"]
    path = root / "shared.jsonl"
    require(
        p["experiment"] == "E6" and p["variant"] == tag
        and p["settings"]["root"] == model
        and all(p[k] == v for k, v in panel.pins("E6").items())
        and p["schedule"] == [{"repetition": 1, "seed": 101}],
        f"Wrong E6 protocol: {root}",
    )
    require(sha(path) == cache["trace_sha256"], f"Modified E6 journal: {path}")
    rows = [r for e in jsonl(path) if e.get("event") == "labels" for r in e["rows"]]
    require(benchmark.digest(rows) == cache["labels_sha256"], "Bad E6 label hash")
    return rows, {"file": str(path), "labels_sha256": cache["labels_sha256"], "trace_sha256": cache["trace_sha256"]}

def vectors(rows, n):
    require([r["idx"] for r in rows] == list(range(n)), "Missing, duplicate or unordered IDs")
    labs = [r["label"] if r["label"] is not None else records.FAIL for r in rows]
    conf = [float(r["confidence"]) if lab != records.FAIL else 0.0 for r, lab in zip(rows, labs)]
    require(all(x in (*records.LABELS, records.FAIL) for x in labs), "Unknown label")
    require(all(0 <= v <= 1 for v in conf), "Invalid confidence")
    return labs, conf

def pick(state, conf, pending, rank, policy, size, frozen=None):
    # No oracle data or answer-quality measurement enters this function.
    if policy == "random":
        order = sorted(pending, key=rank.__getitem__)
    elif policy == "confidence":
        order = sorted(pending, key=lambda i: (conf[i], rank[i]))
    else:
        priority = frozen if frozen is not None else {
            i: (1 - conf[i]) * state.impact(i) for i in pending
        }
        # All arms exhaust the same budgets. Zero impact falls back to confidence.
        order = sorted(pending, key=lambda i: (-priority[i], conf[i], rank[i]))
    return order[:size]

def curve(q, users, dates, cheap, conf, verifier, gold, policy, tie_seed):
    n = len(cheap)
    require(len(gold) == len(verifier) == len(conf) == n, "Unaligned vectors")
    state = LabelState(q, users, dates, cheap, SEM)
    gold_elig = LabelState(q, users, dates, gold, SEM).elig
    def score():
        p, g, tp = pair_stats(state.elig, gold_elig)
        return f1_from_counts(p, g, tp)
    order = list(range(n))
    random.Random(tie_seed).shuffle(order)
    rank = {i: k for k, i in enumerate(order)}
    pending = set(order)
    frozen = ({i: (1-conf[i])*state.impact(i) for i in order}
              if policy == "static-impact" else None)
    budget = [round(f*n) for f in GRID]
    selected, values, counts = [], [], []
    cumulative = Counter()
    batchsize = max(1, int(.01*n))  # matches historical replay
    for b in budget:
        while len(selected) < b:
            batch = pick(state, conf, pending, rank, policy,
                         min(batchsize, b-len(selected)), frozen)
            require(bool(batch), "Unexpected early stop")
            for i in batch:
                before = state.labels[i]
                after = verifier[i]
                if after == records.FAIL:
                    cumulative["failed_checks"] += 1
                    after = before
                cumulative["fixes"] += int(before != gold[i] and after == gold[i])
                cumulative["breaks"] += int(before == gold[i] and after != gold[i])
                cumulative["both_wrong_changed"] += int(before != gold[i] and after != gold[i] and before != after)
                state.set_label(i, after)
                pending.remove(i)
                selected.append(i)
        values.append(score())
        counts.append(dict(checked=len(selected), **cumulative))
    expected_labels = [b if b != records.FAIL else a for a,b in zip(cheap, verifier)]
    require(state.labels == expected_labels and len(set(selected)) == n, "Full-budget invariant failed")
    require(abs(values[-1] - f1_from_counts(*pair_stats(
        LabelState(q, users, dates, expected_labels, SEM).elig, gold_elig
    ))) < 1e-12, "Full-budget score invariant failed")
    if list(verifier) == list(gold):
        require(values[-1] == 1.0 and cumulative["breaks"] == 0, "Oracle invariant failed")
    return dict(budgets=budget, f1=values, counts=counts, picks=selected,
                auc_0_30=trapz_auc([b/n for b in budget], values, .30),
                auc_0_100=trapz_auc([b/n for b in budget], values, 1.0))

def cases(data_root, exp):
    users, dates, gold, _ = benchmark.references(data_root)
    for rep, seed in enumerate(panel.SEEDS, 1):
        strong, s_meta = e1_rows(exp, "strong", "Qwen3-32B", rep, seed)
        strong, _ = vectors(strong, len(gold))
        for tag, model in (("4b", "Qwen3-4B"), ("weak", "Qwen3-8B")):
            cheap, c_meta = e1_rows(exp, tag, model, rep, seed)
            cheap, conf = vectors(cheap, len(gold))
            yield (16384, model, seed, users, dates, cheap, conf, strong, gold,
                   {"cheap": c_meta, "strong": s_meta})
    gold, _ = panel.references(data_root)
    ctx = data.load_context(data_root, 32768)
    rr = records.parse_context(ctx["text"], min_parse_rate=1)
    cheap, c_meta = e6_rows(exp, "cheap-only", 866132, "Qwen3-4B")
    strong, s_meta = e6_rows(exp, "strong-only", 866135, "Qwen3-32B")
    cheap, conf = vectors(cheap, len(gold))
    strong, _ = vectors(strong, len(gold))
    yield (32768, "Qwen3-4B", 101, [r.user for r in rr], [r.date for r in rr],
           cheap, conf, strong, gold, {"cheap": c_meta, "strong": s_meta})

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--experiments", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tie-seeds", type=int, nargs="+", default=[0,1,2])
    args = p.parse_args()
    require(len(set(args.tie_seeds)) == len(args.tie_seeds), "Duplicate tie seeds")
    validated = list(cases(args.data, args.experiments))
    args.out.mkdir(parents=True, exist_ok=False)
    meta = dict(grid=GRID, tie_seeds=args.tie_seeds, policies=POLICIES,
                budget_unit="records", diagnostic_only=True, query_ids=list(range(1,21)),
                cases=[dict(window=c[0], cheap_model=c[1], label_seed=c[2], sources=c[-1]) for c in validated])
    (args.out / "protocol.json").write_text(json.dumps(meta, indent=2)+"\n")
    grouped = defaultdict(list)
    start = time.monotonic()
    with (args.out / "curves.jsonl").open("x") as out:
        for length, model, seed, users, dates, cheap, conf, strong, gold, sources in validated:
            for qid,q in sorted(queries.QUERIES.items()):
                for tie in args.tie_seeds:
                    for policy in POLICIES:
                        both = {}
                        for name, verifier in (("real",strong),("oracle",gold)):
                            c = curve(q,users,dates,cheap,conf,verifier,gold,policy,tie)
                            row = dict(window=length, cheap_model=model,label_seed=seed,
                                       query_id=qid,tie_seed=tie,policy=policy,verifier=name,**c)
                            out.write(json.dumps(row, allow_nan=False)+"\n")
                            grouped[length, model, policy, name].append(c)
                            both[name]=c
                        if policy != "adaptive-impact":
                            require(both["real"]["picks"] == both["oracle"]["picks"],
                                    "Fixed policy changed selected records across verifier arms")
            out.flush()
            print(f"Done {length} {model} label seed {seed} ({time.monotonic()-start:.1f}s)",flush=True)
    summary=[]
    print("\nMacro pair-F1 by offered count fraction; all 20 queries; descriptive only")
    print("window  cheap       policy          verifier   F1@0    F1@10%  F1@20%  F1@30%  F1@100% AUC0-30",flush=True)
    for (length, model, policy, verifier), curves in sorted(grouped.items()):
        row = dict(window=length,cheap_model=model,policy=policy,verifier=verifier,n_curves=len(curves))
        for f in GRID:
            k=GRID.index(f)
            row[f"f1_at_{f:g}"]=mean(c["f1"][k] for c in curves)
            for name in ("fixes","breaks","failed_checks","both_wrong_changed"):
                row[f"{name}_at_{f:g}"]=mean(c["counts"][k].get(name,0) for c in curves)
        for key in ("auc_0_30","auc_0_100"):
            row[key]=mean(c[key] for c in curves)
        summary.append(row)
        print(f"{length:5}   {model:11} {policy:15} {verifier:8} " +
              " ".join(f"{row[f'f1_at_{f:g}']:7.4f}" for f in (0,.1,.2,.3,1))+
              f" {row['auc_0_30']:7.4f}")
    with (args.out/"summary.csv").open("x", newline="") as f:
        w=csv.DictWriter(f, fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
    print("\nOracle minus real F1 at 10%, 20%, 30%; static ranking holds selection fixed")
    for length,model,_ in sorted({(c[0],c[1],0) for c in validated}):
        for policy in POLICIES:
            a=next(r for r in summary if (r["window"],r["cheap_model"],r["policy"],r["verifier"])==(length,model,policy,"oracle"))
            b=next(r for r in summary if (r["window"],r["cheap_model"],r["policy"],r["verifier"])==(length,model,policy,"real"))
            print(length,model,policy,*(f"{a[f'f1_at_{f:g}']-b[f'f1_at_{f:g}']:+.4f}" for f in (.1,.2,.3)))
    print(f"Saved {args.out}",flush=True)

if __name__ == "__main__":
    main()
