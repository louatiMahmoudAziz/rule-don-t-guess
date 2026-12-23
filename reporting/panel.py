"""Verify the fixed 32K comparison and 16K repeat journals before tabulation."""

from baselines.evidence import events, read_query, sha
from e0.protocol import load
from e3.calls import accounting
from e6 import panel, runner
from oolong_pairs import records, scorer
from .compare import finish, macro, query
from .failures import annotate, counts, validate_counts


def agent_task(path, settings):
    """Check effective model and sampling for each turn, including recursive calls."""
    journal = events(path)
    task = next(journal, None)
    if not task or task["event"] != "task":
        raise ValueError("Missing agent task")
    for e in journal:
        if e["event"] != "request":
            continue
        body = e["body"]
        if (
            body["seed"] != settings["seed"] + e["call_id"] - 1 - e["retry"]
            or not 0 <= e["retry"] <= settings["retries"]
            or not 0 < e["timeout"] <= settings["request_seconds"]
            or not settings["wall_seconds"]
            and e["timeout"] != settings["request_seconds"]
            or body["model"] != settings[e["role"]]
            or body["max_tokens"] != settings[e["role"] + "_output"]
            or body["temperature"] != 0.7
            or body["top_p"] != 1.0
            or body["chat_template_kwargs"] != {"enable_thinking": False}
        ):
            raise ValueError("Unexpected agent request settings or seed")
    return task


def panel_rows(root, p, targets, data, truth):
    runner.validate(p)
    name, variant = p["experiment"], p["variant"]
    s = load(root / "summary.json")
    cached = variant in (*runner.PASSES, *runner.OURS)
    files = {"protocol.json"} | {
        f"rep-{spec['repetition']:02d}/q{i:02d}.jsonl" for spec in p["schedule"] for i in panel.IDS
    }
    if cached:
        files.update(("shared.jsonl", "cache.json"))
    if (
        s["experiment"] != name
        or s["variant"] != variant
        or len(s["repetitions"]) != len(p["schedule"])
        or set(s["traces"]) != files
        or s["traces"] != runner.hashes(root)
        or ("cache_sha256" in p) != (variant in runner.OURS)
    ):
        raise ValueError("Modified panel traces or inconsistent coverage")
    if data:
        context, records_in, questions = panel.inputs(data, name)
    shared, seconds, extra = [], 0, {}
    if cached:
        cache = load(root / "cache.json")
        if (
            variant in runner.PASSES
            and cache["protocol"] != p
            or (variant in runner.OURS and p["cache_sha256"] != sha(root / "cache.json"))
        ):
            raise ValueError("Inconsistent cache provenance")
        labels, shared = runner.read_labels(root, cache, p)
        seconds = cache["latency_seconds"]
        sequence = [r["label"] for r in labels]
        if (
            sequence.count(records.FAIL) != s["failed_records"]
            or truth is not None
            and sum(a == b for a, b in zip(sequence, truth, strict=True)) / len(sequence)
            != s["classification_accuracy"]
        ):
            raise ValueError("Classification evidence disagrees with summary")
        extra.update(
            classification_accuracy=s["classification_accuracy"],
            failed_records=s["failed_records"],
            cache_sha256=cache["trace_sha256"],
        )
    attempts, results = [], []
    for spec, rep in zip(p["schedule"], s["repetitions"], strict=True):
        if any(rep[k] != v for k, v in spec.items()) or [q["query_id"] for q in rep["queries"]] != list(
            panel.IDS
        ):
            raise ValueError("Unexpected panel seed or query order")
        settings = dict(p["settings"], seed=spec["seed"])
        rows, local = [], []
        for item in rep["queries"]:
            qid = item["query_id"]
            path = root / f"rep-{spec['repetition']:02d}" / f"q{qid:02d}.jsonl"
            end, calls = read_query(path, settings)
            task = agent_task(path, settings) if variant in runner.AGENTS else next(events(path))
            if (
                task["event"] != "task"
                or task.get("query_id", qid) != qid
                or task.get("variant", variant) != variant
                or data
                and (
                    task["question"] != questions[qid]
                    or variant not in runner.PASSES
                    and task["context"] != context
                )
                or end != {k: v for k, v in item.items() if k not in ("query_id", "pairs")}
            ):
                raise ValueError("Summary or input disagrees with task journal")
            if variant in runner.PASSES and (
                calls
                or task["labels_sha256"] != cache["labels_sha256"]
                or data
                and scorer.parse_pairs(end["answer"]) != panel.answer(qid, records_in, sequence)
            ):
                raise ValueError("Inconsistent deterministic prediction")
            used = (
                variant in runner.PASSES
                or variant in runner.OURS
                and any(
                    e["event"] == "route" and (e["chosen"] or {}).get("g") == "ClassifyBatch"
                    for e in events(path)
                )
            )
            row = query(qid, end, item["pairs"], calls, shared if used else [], targets)
            if variant == "codeact":
                annotate(row, end, path, settings)
            rows.append(row)
            local.extend(calls)
        if rep["usage"] != accounting(shared + local) or rep["mean_f1"] != macro(rows)["f1"]:
            raise ValueError("Panel repetition disagrees with evidence")
        if variant == "codeact":
            validate_counts(rep, rows)
        attempts.extend(local)
        results.append(
            finish(
                root,
                name,
                variant,
                spec["seed"],
                rows,
                shared,
                local,
                seconds,
                repetition=spec["repetition"],
                settings=settings,
                model=settings["root"],
                context_length=p["context_length"],
                deployment=p["deployment"],
                new_usage=accounting(local if variant in runner.OURS else shared + local),
                **({"failure_counts": counts(rows)} if variant == "codeact" else {}),
                **extra,
            )
        )
    if (
        s["usage"] != accounting(shared + attempts)
        or s["shared_usage"] != accounting(shared)
        or s["new_usage"] != accounting(attempts if variant in runner.OURS else shared + attempts)
        or s["failures"] != sum(r["failures"] for r in results)
    ):
        raise ValueError("Panel accounting mismatch")
    if variant == "codeact":
        validate_counts(s, [row for r in results for row in r["queries"]])
    return results
