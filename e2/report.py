"""Replay all attempts once. Keep costs of shared evidence distinct from arm costs."""

from __future__ import annotations

from dataclasses import asdict
from statistics import mean

from baselines.evidence import check_protocol, events, read_cache, read_query, sha
from e0.protocol import load
from e1 import benchmark
from e3.__main__ import score
from e3.calls import accounting
from inference_cost import summarize
from reporting.compare import finish, query
from .runner import ARMS, Design, folder, schedule


def journal(root, pair, method, settings, hashes):
    path = folder(root, pair) / f"{method}.jsonl"
    hashes[path.relative_to(root).as_posix()] = sha(path)
    end, calls = read_query(path, settings)
    start = next(events(path))
    if (
        start["event"] != "task"
        or start["method"] != method
        or end["method"] != method
        or any(start[k] != v for k, v in pair.items())
    ):
        raise ValueError("Mismatched E2 trajectory")
    requests = (r for r in events(path) if r["event"] == "request")
    for call, req in zip(calls, requests, strict=True):
        stage = req["stage"]
        allowed = {"rule": {"verify"}, "llm": {"plan", "verify"}, "interpret": {"interpret"}}
        if stage not in allowed[method] or req["role"] != "root":
            raise ValueError("Unexpected inference stage")
        call.update(stage=stage, retry=req["retry"])
    return end, calls


def by_stage(calls):
    return {s: summarize(c for c in calls if c["stage"] == s) for s in ("interpret", "plan", "verify")}


def cost(calls):
    return summarize(calls)["normalized_cost"]["total"]


def build(root, p, targets, stored=None):
    check_protocol(p)
    design = Design(tuple(p["design"]["seeds"]), p["design"]["cap"])
    if (
        p["experiment"] != "E2"
        or p["schedule"] != list(schedule(design))
        or p["semantics"] != asdict(benchmark.SEMANTICS)
        or p["settings"]["root"] != "Qwen3-32B"
        or sha(root / "inputs.json") != p["inputs_sha256"]
    ):
        raise ValueError("Invalid E2 design or inputs")
    _, cache = read_cache(root, p["cache"])
    hashes = {"protocol.json": sha(root / "protocol.json"), "shared.jsonl": sha(root / "shared.jsonl")}
    rows, pairs, live, reps = [], [], [], []
    for rep, seed in enumerate(design.seeds, 1):
        results = {a: [] for a in ARMS}
        calls = {a: [] for a in ARMS}
        shared = []
        seconds = 0.0
        for pair in p["schedule"]:
            if pair["repetition"] != rep:
                continue
            qid = pair["query_id"]
            interp, common = journal(root, pair, "interpret", p["settings"], hashes)
            shared.extend(common)
            live.extend(common)
            seconds += interp["latency_seconds"]
            metrics = {}
            for arm in pair["order"]:
                end, attempts = journal(root, pair, arm, p["settings"], hashes)
                calls[arm].extend(attempts)
                live.extend(attempts)
                scores = (
                    score(end, targets[qid])
                    if targets is not None
                    else stored["pairs"][len(pairs)][arm]["pairs"]
                )
                row = query(qid, end, scores, attempts, cache + common, None)
                row["by_stage"] = by_stage(attempts)
                results[arm].append(row)
                metrics[arm] = dict(
                    pairs=scores,
                    status=end["status"],
                    verified=end["details"].get("verified", 0),
                    standalone_cost=cost(cache + common + attempts),
                )
            rule, llm = (metrics[a] for a in ARMS)
            left, right = rule["standalone_cost"], llm["standalone_cost"]
            pairs.append(
                dict(
                    **pair,
                    **metrics,
                    interpret_status=interp["status"],
                    rule_minus_llm_f1=rule["pairs"]["f1"] - llm["pairs"]["f1"],
                    rule_minus_llm_cost=left - right if None not in (left, right) else None,
                )
            )
        for arm in ARMS:
            # One shared cache and one common interpretation per question in a standalone arm.
            rows.append(
                finish(
                    root,
                    "E2",
                    arm,
                    seed,
                    results[arm],
                    cache + shared,
                    calls[arm],
                    p["cache"]["latency_seconds"] + seconds,
                    repetition=rep,
                    model=p["settings"]["root"],
                    cache_sha256=p["cache"]["trace_sha256"],
                    by_stage=by_stage(shared + calls[arm]),
                    arm_usage=accounting(calls[arm]),
                )
            )
        reps.append(
            dict(
                repetition=rep,
                seed=seed,
                mean_rule_minus_llm_f1=mean(
                    x["rule_minus_llm_f1"] for x in pairs if x["repetition"] == rep
                ),
                new_usage=accounting(shared + calls["rule"] + calls["llm"]),
            )
        )
    return dict(
        experiment="E2",
        price_version=p["price_version"],
        coefficients=p["coefficients"],
        traces=hashes,
        runs=rows,
        pairs=pairs,
        repetitions=reps,
        failures=sum(r["failures"] for r in rows),
        mean_rule_minus_llm_f1=mean(r["rule_minus_llm_f1"] for r in pairs),
        by_stage=by_stage(live),
        new_usage=accounting(live),
        cache_usage=accounting(cache),
        usage=accounting(cache + live),
    )


def comparison_rows(root, p, targets):
    stored = load(root / "summary.json")
    evidence = [root / "protocol.json", root / "shared.jsonl", *root.glob("rep-*/q*/*.jsonl")]
    if stored["traces"] != {path.relative_to(root).as_posix(): sha(path) for path in evidence}:
        raise ValueError("Modified or incomplete E2 journals")
    replay = build(root, p, targets, stored)
    # A run may be moved to a different machine after collection.
    for row in stored["runs"]:
        row["source"] = str(root)
    if replay != stored:
        raise ValueError("E2 summary disagrees with the paired journals")
    return replay["runs"]
