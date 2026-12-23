"""Replay explicitly scoped diagnostics and selective Direct reruns."""

from dataclasses import asdict
import math

from baselines import runner as base
from baselines.evidence import ALL, check_protocol, events, read_query, sha
from e0.protocol import load
from e1 import benchmark
from e3.calls import accounting
from e5.diagnostic import specification
from e6 import panel, runner
from inference_cost import summarize
from .compare import finish, macro, query
from .failures import annotate, counts, failure_kind, validate_counts
from .panel import agent_task


def diagnostic_row(root, p, targets, data):
    name = p["experiment"]
    if name == "E5":
        check_protocol(p)
        if p["semantics"] != asdict(benchmark.SEMANTICS) or p["queries"] != list(ALL):
            raise ValueError("Incompatible E5 diagnostic protocol")
    elif name in ("E6", "E7"):
        runner.validate(p)
    spec = p["diagnostic"]
    qid = spec["query_id"]
    if spec != specification(p, qid, spec["repetition"]):
        raise ValueError("Incompatible diagnostic schedule")
    settings = dict(p["settings"], seed=spec["seed"])
    path = root / f"q{qid:02d}.jsonl"
    summary = load(root / "summary.json")
    if (
        summary["experiment"] != name
        or summary["variant"] != "codeact"
        or summary["diagnostic"] != spec
        or summary["traces"] != {path.name: sha(path)}
        or sorted(f.name for f in root.glob("*.jsonl")) != [path.name]
        or len(summary["queries"]) != 1
        or summary["queries"][0]["query_id"] != qid
    ):
        raise ValueError("Inconsistent or modified diagnostic evidence")
    item = summary["queries"][0]
    end, calls = read_query(path, settings)
    task = agent_task(path, settings)
    if (
        end != {k: v for k, v in item.items() if k not in ("pairs", "query_id")}
        or task["query_id"] != qid
        or task["variant"] != "codeact"
        or end["method"] != "codeact"
    ):
        raise ValueError("Diagnostic summary disagrees with the journal")
    if data:
        context, _, questions = base.inputs(data) if name == "E5" else panel.inputs(data, name)
        if task["context"] != context or task["question"] != questions[qid]:
            raise ValueError("Diagnostic task differs from pinned inputs")
    row = annotate(query(qid, end, item["pairs"], calls, [], targets), end, path, settings)
    if (
        summary["usage"] != accounting(calls)
        or summary["new_usage"] != accounting(calls)
        or summary["shared_usage"] != accounting([])
        or summary["mean_f1"] != row["f1"]
        or summary["failures"] != int(end["status"] in ("failed", "limit"))
    ):
        raise ValueError("Diagnostic accounting mismatch")
    validate_counts(summary, [row])
    return finish(
        root,
        name,
        "codeact",
        settings["seed"],
        [row],
        [],
        calls,
        run_kind="diagnostic",
        diagnostic=spec,
        repetition=spec["repetition"],
        settings=settings,
        model=settings["root"],
        context_length=p["context_length"],
        deployment=p.get("deployment", "standard"),
        new_usage=accounting(calls),
        failure_counts=counts([row]),
    )


def retry_row(root, p, targets, data):
    from e5.retry_direct import read_retry

    inputs = {}
    if data:
        context, _, questions = base.inputs(data)
        inputs.update(context=context, questions=questions)
    (results, original, fresh, selected, original_by_qid) = read_retry(root, p, **inputs)
    summary = load(root / "summary.json")
    expected = {f"q{i:02d}.jsonl" for i in ALL}
    paths = {path.name: sha(path) for path in root.glob("*.jsonl")}
    if set(paths) != expected or paths != summary["traces"]:
        raise ValueError("Modified or incomplete Direct retry journals")
    old_protocol = load(root / "original" / "protocol.json")
    settings = p["settings"]
    old_settings = old_protocol["settings"]
    meta = p["direct_retry"]
    rows = []
    original_failures = []
    for (qid, end, selected_calls), item in zip(results, summary["queries"], strict=True):
        path = root / f"q{qid:02d}.jsonl"
        if qid != item["query_id"] or end != {
            k: v for k, v in item.items() if k not in ("query_id", "pairs")
        }:
            raise ValueError("Direct retry summary disagrees with selected journal")
        carried = qid in meta["carried"]
        old_calls = original_by_qid[qid]
        new_calls = [] if carried else selected_calls
        row = annotate(
            query(qid, end, item["pairs"], old_calls + new_calls, [], targets, reused=carried),
            end,
            path,
            old_settings if carried else settings,
        )
        original_status = meta["original_status"][str(qid)]
        original_kind = None
        original_seconds = None if original_status == "interrupted" else 0
        if original_status not in ("interrupted", "not_started"):
            original_path = root / "original" / path.name
            original_end = next(e for e in events(original_path) if e["event"] == "query_end")
            original_kind = failure_kind(original_end, original_path)
            original_seconds = original_end["latency_seconds"]
        elif original_status == "interrupted":
            original_kind = "interrupted"
        row.update(
            original_status=original_status,
            original_failure_kind=original_kind,
            original_request_seconds=old_settings["request_seconds"],
            original_usage=summarize(old_calls),
            new_usage=summarize(new_calls),
            selected_usage=summarize(selected_calls),
            interrupted_attempts=sum(c["interrupted"] for c in old_calls),
            original_elapsed_seconds=original_seconds,
            original_elapsed_known_seconds=original_seconds
            if original_seconds is not None
            else sum(c["latency_seconds"] or 0 for c in old_calls),
            new_elapsed_seconds=0 if carried else end["latency_seconds"],
        )
        original_failures.append(dict(failure_kind=original_kind))
        rows.append(row)
    old_usage, new_usage, selected_usage = (accounting(calls) for calls in (original, fresh, selected))
    if (
        summary["variant"] != "direct"
        or summary["usage"] != accounting(original + fresh)
        or summary["original_usage"] != old_usage
        or summary["new_usage"] != new_usage
        or summary["selected_usage"] != selected_usage
        or summary["shared_usage"] != accounting([])
        or not math.isclose(summary["mean_f1"], macro(rows)["f1"])
        or summary["failures"] != sum(r["status"] in ("failed", "limit") for r in rows)
    ):
        raise ValueError("Direct retry accounting mismatch")
    validate_counts(summary, rows)
    row = finish(
        root,
        "E5",
        "direct",
        settings["seed"],
        rows,
        [],
        original + fresh,
        run_kind="direct-retry",
        settings=settings,
        model=settings["root"],
        original_usage=old_usage,
        new_usage=new_usage,
        selected_usage=selected_usage,
        original_request_seconds=old_settings["request_seconds"],
        direct_retry=meta,
        failure_counts=counts(rows),
        original_failure_counts=counts(original_failures),
        original_interrupted_queries=sum(r["original_status"] == "interrupted" for r in rows),
        interrupted_attempts=sum(c["interrupted"] for c in original),
    )
    row["selected_elapsed_seconds"] = row["elapsed_seconds"]
    row["elapsed_seconds_scope"] = "selected_trajectories"
    row["original_elapsed_known_seconds"] = sum(r["original_elapsed_known_seconds"] for r in rows)
    row["original_elapsed_seconds"] = (
        None
        if any(r["original_elapsed_seconds"] is None for r in rows)
        else row["original_elapsed_known_seconds"]
    )
    row["new_elapsed_seconds"] = sum(r["new_elapsed_seconds"] for r in rows)
    return row
