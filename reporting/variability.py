"""Descriptive variability on aligned trajectories, without counting an E5 run twice."""

from pathlib import Path
from statistics import mean, stdev

from baselines.evidence import compatible_sources, events
from e0.protocol import load
from e6 import panel
from .panel import agent_task


def matched(original, repeat):
    first, second = Path(original["source"]), Path(repeat["source"])
    left, right = (load(folder / "protocol.json") for folder in (first, second))
    fields = (
        "variant",
        "frozen_harness",
        "rlms",
        "server",
        "sampling",
        "semantics",
        "context_sha256",
        "official_sha256",
        "price_version",
        "coefficients",
    )

    def scientific(p):
        return {
            k: v
            for k, v in p["settings"].items()
            if k not in ("root_port", "recursive_port", "request_seconds")
        }

    if (
        any(left[k] != right[k] for k in fields)
        or not compatible_sources(left["sources"], right["sources"])
        or scientific(left) != scientific(right)
        or original["seed"] != panel.SEEDS[0]
    ):
        raise ValueError("Incompatible E5 baseline for E7")
    for i in panel.IDS:
        path = f"q{i:02d}.jsonl"
        task = agent_task(first / path, left["settings"])
        for rep in ("rep-02", "rep-03"):
            other = next(events(second / rep / path))
            if any(task[k] != other[k] for k in ("context", "question")):
                raise ValueError("Different E5 and E7 tasks")
    old_timeout = left["settings"]["request_seconds"]
    new_timeout = right["settings"]["request_seconds"]
    if old_timeout != new_timeout:
        return f"E5 request timeout {old_timeout}s differs from E7 {new_timeout}s"
    return None


def variability(runs):
    output = []
    for variant in ("rlm", "codeact"):
        repeats = [
            r
            for r in runs
            if r["experiment"] == "E7"
            and r["variant"] == variant
            and r.get("run_kind", "standard") == "standard"
        ]
        if not repeats:
            continue
        originals = [
            r
            for r in runs
            if r["experiment"] == "E5"
            and r["variant"] == variant
            and r.get("run_kind", "standard") == "standard"
            and (variant != "rlm" or r["settings"]["variant"] == "relaxed")
        ]
        if len(originals) > 1 or [r["seed"] for r in repeats] != list(panel.SEEDS[1:]):
            raise ValueError("Supply one E7 directory and at most one matching E5 run per agent")
        reason = matched(originals[0], repeats[0]) if originals else "missing E5"
        if reason:
            originals = []
        group = originals + repeats
        by_seed = [{q["query_id"]: q for q in run["queries"]} for run in group]
        for qid in (None, *panel.IDS):
            ids = panel.IDS if qid is None else (qid,)
            scores = [mean(row[i]["f1"] for i in ids) for row in by_seed]
            statuses = [row[i]["status"] for row in by_seed for i in ids]
            output.append(
                dict(
                    variant=variant,
                    context_length=16384,
                    query_id=qid or "macro",
                    n=len(group),
                    provisional=not originals,
                    provisional_reason=reason,
                    request_seconds=repeats[0]["settings"]["request_seconds"],
                    mean_f1=mean(scores),
                    sample_sd_f1=stdev(scores),
                    failures=sum(s in ("failed", "limit") for s in statuses),
                    timeout_failures=sum(
                        row[i].get("failure_kind") == "inference_timeout" for row in by_seed for i in ids
                    )
                    if variant == "codeact"
                    else None,
                    fallbacks=statuses.count("fallback"),
                    **{
                        f"f1_seed_{seed}": next(
                            (v for r, v in zip(group, scores) if r["seed"] == seed), None
                        )
                        for seed in panel.SEEDS
                    },
                )
            )
    return output
