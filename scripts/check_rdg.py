"""Offline regression against the pilot. Reference answers never enter the controller."""

import argparse
import hashlib
import json
from pathlib import Path

from oolong_pairs import data, oracle, queries, records, replay, replay_ext
from oolong_pairs.state import LabelState, pair_stats, f1_from_counts
from rdg.backends import Cached
from rdg.contracts import Contract
from rdg.engine import Session
from rdg.graph import Graph, Op, Observation
from rdg.routes import Rules
from rdg.tasks import extract, pair_task
from scripts.run_replay import load_labels


def check(items, query, initial, conf, strong, reference, policy, seed=0, grid=replay.DEFAULT_GRID):
    n = len(items)
    users = [r.key for r in items]
    dates = [r.when for r in items]
    old = LabelState(query, users, dates, initial)
    curve = replay_ext.run_ext(policy, old, conf, strong, reference, grid, seed=seed)
    generator = Rules(
        "static"
        if policy.startswith("static")
        else "adaptive"
        if policy.startswith("dynamic")
        else policy,
        weight_confidence="_only" not in policy,
    )
    contract = Contract(
        n, batch=max(1, int(n * 0.01)), fallback=policy.endswith("_fb"), seed=seed, classify_batch=128
    )
    graph = Graph(pair_task(query), items)
    cache = Cached(
        [Observation(label, c) for label, c in zip(initial, conf)],
        [Observation(label, 0) for label in strong],
    )
    run = Session(graph, contract, cache, generator)
    for limit, expected_spend, expected_score in zip(curve.budgets, curve.spent, curve.f1, strict=True):
        run.advance(limit)
        score = f1_from_counts(*pair_stats(graph.answer.flags, reference))
        if run.error or score != expected_score or run.verified != expected_spend:
            raise AssertionError(
                (query.qid, policy, limit, expected_score, score, expected_spend, run.verified)
            )
    picked = [i for e in run.events if e.operation == Op.VERIFY and e.receipt for i in e.chosen.ids]
    if picked != [p.idx for p in curve.picks] or graph.answer.flags != old.elig:
        raise AssertionError((query.qid, policy, "verification order or final answer differs"))
    return len(picked)


def context(config):
    root, window, policies, seed, qids = config
    ctx = data.load_context(root / "data", window)
    items = extract(ctx["text"])
    rows = records.parse_context(ctx["text_with_labels"], with_labels=True)
    records.check_alignment(records.parse_context(ctx["text"]), rows)
    initial, conf, _ = load_labels(root / "labels" / f"cheap_{window}.jsonl", len(items))
    strong, _, _ = load_labels(root / "labels" / f"strong_{window}.jsonl", len(items))
    picks = 0
    for qid in qids:
        q = queries.QUERIES[qid]
        ref = oracle.gold_eligibility(
            q, [r.user for r in rows], [r.date for r in rows], [r.gold for r in rows]
        )
        for policy in policies:
            picks += check(items, q, initial, conf, strong, ref, policy, seed)
    return {"window": window, "queries": len(qids), "policies": len(policies), "picks": picks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Folder containing data/ and labels/")
    parser.add_argument("--windows", nargs="+", type=int, default=[8192, 16384, 32768, 65536, 131072])
    parser.add_argument(
        "--policies",
        nargs="+",
        choices=replay_ext.POLICIES,
        default=["dynamic_stop", "dynamic_fb", "confidence"],
    )
    parser.add_argument(
        "--queries", type=int, nargs="+", choices=queries.QUERIES, default=list(queries.QUERIES)
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[1]
    frozen = json.loads((project / "HARNESS_FROZEN.json").read_bytes())
    fingerprint = hashlib.sha256(
        b"".join((project / f).read_bytes() for f in frozen["files"])
    ).hexdigest()[:12]
    if fingerprint != frozen["harness_version"]:
        raise SystemExit("The frozen pilot fingerprint has changed")
    data.verify_manifest(args.root / "data")
    jobs = [(args.root, n, args.policies, args.seed, args.queries) for n in args.windows]
    results = []
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for row in pool.map(context, jobs):
            print("Matched", row, flush=True)
            results.append(row)
    report = dict(
        harness=fingerprint,
        policies=args.policies,
        seed=args.seed,
        grid=replay.DEFAULT_GRID,
        queries=args.queries,
        matches=results,
    )
    if args.out:
        args.out.parent.mkdir(exist_ok=True, parents=True)
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
