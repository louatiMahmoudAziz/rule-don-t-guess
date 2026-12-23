"""Reconstruct every charge from immutable evidence and compare matched question sets."""

from __future__ import annotations

import csv
from dataclasses import asdict
import math
from statistics import mean

from baselines.evidence import ALL, PRICES, check_protocol, events, read_cache, read_query, sha
from e0.protocol import load, write_new
from e0.reprice import _calls, _rate
from e1 import benchmark
from e3.__main__ import QUERIES, score
from e3.calls import accounting
from e6 import panel
from inference_cost import PRICING_VERSION, summarize
from .failures import annotate, counts, validate_counts

METRICS = ("precision", "recall", "f1")


def macro(rows):
    return {k: mean(r[k] for r in rows) for k in METRICS}


def query(qid, result, pairs, attempts, shared, targets, *, reused=False):
    if any(not 0 <= pairs[k] <= 1 for k in METRICS):
        raise ValueError("Invalid score")
    if targets and score(result, targets[qid]) != pairs:
        raise ValueError(f"Score mismatch for query {qid}")
    return dict(
        query_id=qid,
        status=result["status"],
        method=result.get("method"),
        error=result.get("error"),
        latency_seconds=result["latency_seconds"],
        details=result.get("details"),
        reused=reused,
        **pairs,
        marginal=summarize(attempts),
        standalone=summarize(shared + attempts),
    )


def finish(path, experiment, variant, seed, rows, shared, attempts, shared_seconds=0, **extra):
    return dict(
        source=str(path),
        protocol_sha256=sha(path / "protocol.json"),
        experiment=experiment,
        variant=variant,
        seed=seed,
        queries=rows,
        coverage=len(rows),
        macro=macro(rows),
        audit_four=macro([r for r in rows if r["query_id"] in QUERIES])
        if set(QUERIES).issubset(r["query_id"] for r in rows)
        else None,
        failures=sum(r["status"] in ("failed", "limit") for r in rows),
        fallbacks=sum(r["status"] == "fallback" for r in rows),
        shared_usage=accounting(shared),
        usage=accounting(shared + attempts),
        shared_seconds=shared_seconds,
        elapsed_seconds=shared_seconds + sum(r["latency_seconds"] for r in rows),
        **extra,
    )


def e1_rows(root, manifest, targets, model):
    p = manifest["protocol"]
    seeds = p["settings"]["seeds"]
    if (
        p["experiment"] != "E1"
        or benchmark.digest(p) != manifest["run_id"]
        or len(seeds) != 3
        or len(set(seeds)) != 3
        or p["records"] != benchmark.COUNT
        or p["batch_size"] != 25
        or p["context"] != benchmark.CONTEXT
        or p["window"] != benchmark.WINDOW
        or p["context_sha256"] != benchmark.CONTEXT_SHA
        or p["official_pairs_sha256"] != benchmark.PAIRS_SHA
        or p["semantics"] != asdict(benchmark.SEMANTICS)
    ):
        raise ValueError("Incompatible E1 protocol")
    rates = _rate(p, None, model)
    for rep, seed in enumerate(seeds, 1):
        folder = root / f"rep-{rep:02d}"
        s = load(folder / "scores.json")
        classification = s["classification"]
        calls = [dict(role="root", **c) for c in _calls(root, manifest, rep, seed, rates)]
        labels = [r for f in sorted((folder / "batches").glob("*.json")) for r in load(f)["rows"]]
        if (
            s["run_id"] != manifest["run_id"]
            or classification["seed"] != seed
            or s["labels_sha256"] != benchmark.digest(labels)
            or classification["attempts"] != len(calls)
            or [r["query_id"] for r in s["queries"]] != list(ALL)
        ):
            raise ValueError("E1 scores and checkpoints disagree")
        rows = []
        for r in s["queries"]:
            result = dict(answer=r["answer"], status="submitted", latency_seconds=r["scoring_seconds"])
            pairs = dict(
                predicted=r["predicted_pairs"], target=r["reference_pairs"], **{k: r[k] for k in METRICS}
            )
            rows.append(query(r["query_id"], result, pairs, [], calls, targets))
        yield finish(
            root,
            "E1",
            "strong-only",
            seed,
            rows,
            calls,
            [],
            classification["classification_seconds"],
            repetition=rep,
            model=rates.model,
            classification_accuracy=s["classification_accuracy"],
            failed_records=s["failed_records"],
            scoring_seconds=s["scoring_seconds"],
            retries=classification["retries"],
        )


def live_row(root, p, targets):
    check_protocol(p)
    s = load(root / "summary.json")
    experiment = p["experiment"]
    settings = p["settings"]
    if experiment not in ("E3", "E4", "E5"):
        raise ValueError("Expected E1, E3, E4 or E5")
    expected = list(ALL if experiment == "E5" else QUERIES)
    variant = settings["variant"] if experiment == "E3" else p["variant"]
    if (
        p["queries"] != expected
        or [q["query_id"] for q in s["queries"]] != expected
        or s["variant"] != variant
    ):
        raise ValueError("Inconsistent query coverage or variant")
    if experiment != "E3" and (
        p["semantics"] != asdict(benchmark.SEMANTICS)
        or s["traces"] != {f.name: sha(f) for f in root.glob("*.jsonl")}
    ):
        raise ValueError("Modified traces or semantics")
    shared = []
    shared_seconds = 0
    if variant in ("ours-10", "ours-full"):
        _, shared = read_cache(root, p["cache"])
        shared_seconds = p["cache"]["latency_seconds"]
    reused = p.get("reused", {}).get("traces", {})
    if reused and set(reused) != set(map(str, QUERIES)):
        raise ValueError("Inconsistent reuse metadata")
    rows, attempts, fresh = [], [], []
    for item in s["queries"]:
        qid = item["query_id"]
        path = root / f"q{qid:02d}.jsonl"
        end, calls = read_query(path, settings)
        if end != {k: v for k, v in item.items() if k not in ("query_id", "pairs")}:
            raise ValueError("Summary disagrees with query journal")
        carried = str(qid) in reused
        if carried:
            if sha(path) != reused[str(qid)]:
                raise ValueError("Modified reused trajectory")
        else:
            fresh.extend(calls)
        attempts.extend(calls)
        # The pilot charged the cached pass only after interpretation reached ClassifyBatch.
        used = shared and any(
            e["event"] == "route" and (e["chosen"] or {}).get("g") == "ClassifyBatch"
            for e in events(path)
        )
        row = query(qid, end, item["pairs"], calls, shared if used else [], targets, reused=carried)
        if experiment == "E5" and variant in ("direct", "codeact"):
            annotate(row, end, path, settings)
        rows.append(row)
    if (
        s["usage"] != accounting(shared + attempts)
        or not math.isclose(s["mean_f1"], macro(rows)["f1"])
        or (
            experiment != "E3"
            and (s["new_usage"] != accounting(fresh) or s["shared_usage"] != accounting(shared))
        )
    ):
        raise ValueError("Summary disagrees with replayed evidence")
    row = finish(
        root,
        experiment,
        variant,
        settings["seed"],
        rows,
        shared,
        attempts,
        shared_seconds,
        model=settings["root"],
        settings=settings,
        new_usage=accounting(fresh),
        cache_sha256=p.get("cache", {}).get("trace_sha256"),
    )
    if experiment == "E5" and variant in ("direct", "codeact"):
        validate_counts(s, rows)
        row["failure_counts"] = counts(rows)
    return row


def flat(usage):
    cost = usage["normalized_cost"]
    return dict(
        calls=usage["call_count"],
        input_tokens=usage["input_tokens"]["total"],
        output_tokens=usage["output_tokens"]["total"],
        cost=cost["total"],
        known_cost=cost["known_sum"],
        missing_usage=cost["missing_attempts"],
        inference_seconds=usage["latency_seconds"]["total"],
    )


def write_tables(out, runs, variability):
    query_rows, systems = [], []
    for i, r in enumerate(runs, 1):
        key = dict(
            run=i,
            experiment=r["experiment"],
            variant=r["variant"],
            model=r["model"],
            seed=r["seed"],
            context_length=r.get("context_length", benchmark.CONTEXT),
            deployment=r.get("deployment", "standard"),
            run_kind=r.get("run_kind", "standard"),
        )
        if r["variant"] == "rlm":
            key["variant"] += "-" + r["settings"]["variant"]
        failure_counts = r.get("failure_counts", {})
        systems.append(
            dict(
                **key,
                coverage=r["coverage"],
                **r["macro"],
                audit_four_f1=(r["audit_four"] or {}).get("f1"),
                panel_f1=(r["panel"] or {}).get("f1"),
                failures=r["failures"],
                timeout_failures=failure_counts.get("inference_timeout"),
                inference_errors=failure_counts.get("inference_error"),
                reasoning_failures=failure_counts.get("reasoning_failure"),
                limit_failures=failure_counts.get("limit"),
                fallbacks=r["fallbacks"],
                request_seconds=r.get("settings", {}).get("request_seconds"),
                original_request_seconds=r.get("original_request_seconds"),
                seconds=r["elapsed_seconds"],
                elapsed_scope=r.get("elapsed_seconds_scope"),
                **flat(r["usage"]["total"]),
                original_usage_cost=r.get("original_usage", {})
                .get("total", {})
                .get("normalized_cost", {})
                .get("total"),
                new_usage_cost=r.get("new_usage", {})
                .get("total", {})
                .get("normalized_cost", {})
                .get("total"),
                selected_usage_cost=r.get("selected_usage", {})
                .get("total", {})
                .get("normalized_cost", {})
                .get("total"),
            )
        )
        for q in r["queries"]:
            query_rows.append(
                dict(
                    **key,
                    **{
                        k: q[k]
                        for k in (
                            "query_id",
                            "status",
                            "reused",
                            *METRICS,
                            "predicted",
                            "target",
                            "latency_seconds",
                        )
                    },
                    request_seconds=q.get(
                        "request_seconds", r.get("settings", {}).get("request_seconds")
                    ),
                    failure_kind=q.get("failure_kind"),
                    original_status=q.get("original_status"),
                    original_failure_kind=q.get("original_failure_kind"),
                    original_request_seconds=q.get("original_request_seconds"),
                    interrupted_attempts=q.get("interrupted_attempts"),
                    **flat(q["marginal"]),
                    standalone_cost=q["standalone"]["normalized_cost"]["total"],
                )
            )
    for name, rows in (("systems", systems), ("queries", query_rows), ("variability", variability)):
        if not rows:
            continue
        with (out / f"{name}.csv").open("x", encoding="utf8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    with (out / "report.md").open("x", encoding="utf8") as stream:
        stream.write(
            "# OOLONG-Pairs\n\nCompare matching contexts and query sets. A dash means unavailable.\n\n"
        )
        stream.write(
            "| Run | System | Context | Deployment | Run type | Model | Seed | N | Macro F1 | Audit four F1 | Panel F1 | Failures | Timeouts | Deadline (s) | Calls | Units |\n"
            "|---:|---|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n"
        )
        for row in systems:
            stream.write(
                (
                    "| {run} | {experiment} {variant} | {context_length} | {deployment} | {run_kind} | {model} | {seed} | {coverage} | {f1:.4f} | "
                    "{four} | {six} | {failures} | {timeouts} | {deadline} | {calls} | {units} |\n"
                ).format(
                    **row,
                    units=row["cost"] if row["cost"] is not None else "—",
                    four="—" if row["audit_four_f1"] is None else f"{row['audit_four_f1']:.4f}",
                    six="—" if row["panel_f1"] is None else f"{row['panel_f1']:.4f}",
                    timeouts="—" if row["timeout_failures"] is None else row["timeout_failures"],
                    deadline="—" if row["request_seconds"] is None else row["request_seconds"],
                )
            )
        stream.write(
            "\nAudit four covers 2, 7, 12 and 19. Panel F1 covers 1, 4, 8, 10, 11 and 20. Units cover all N questions with shared work "
            "counted once. Reused queries and caches may overlap across rows. Do not sum rows. "
            "E1, pairwise and E6 deterministic pipelines receive the predicate. Other methods receive the question text.\n"
        )
        stream.write(
            "\nDirect and CodeAct report inference timeouts separately from other inference errors, "
            "reasoning failures, and limits. Diagnostic rows describe only one query. "
            "Direct retry costs include the original attempts and fresh retry attempts. "
            "Direct retry elapsed time covers the selected trajectories. "
            "See comparison.json for original, new, and selected usage and per-query request deadlines.\n"
        )
        if variability:
            stream.write(
                "\n## E7 variability at 16K\n\nSample SD uses six-query means across seeds.\n\n"
            )
            for r in variability:
                if r["query_id"] == "macro":
                    note = f" (provisional, {r['provisional_reason']})" if r["provisional"] else ""
                    stream.write(
                        f"- {r['variant']} mean F1 {r['mean_f1']:.4f}, sample SD {r['sample_sd_f1']:.4f}, n={r['n']}{note}\n"
                    )


def compare(paths, out, *, data=None, e1_model=None):
    roots = [path.resolve() for path in paths]
    if not roots or len(roots) != len(set(roots)) or any(out.resolve().is_relative_to(p) for p in roots):
        raise ValueError("Use distinct source runs and a new external output directory")
    references = {}
    runs = []
    for path in roots:
        p = load(path / "protocol.json")
        length = panel.LENGTH if p.get("experiment") == "E6" else benchmark.CONTEXT
        if data and length not in references:
            references[length] = (
                panel.references(data)
                if length == panel.LENGTH
                else (None, benchmark.references(data)[3])
            )
        truth, targets = references.get(length, (None, None))
        if "protocol" in p:
            runs.extend(e1_rows(path, p, targets, e1_model))
        elif "diagnostic" in p:
            from .supplemental import diagnostic_row

            runs.append(diagnostic_row(path, p, targets, data))
        elif "direct_retry" in p:
            from .supplemental import retry_row

            runs.append(retry_row(path, p, targets, data))
        elif p.get("experiment") == "E2":
            from e2.report import comparison_rows

            runs.extend(comparison_rows(path, p, targets))
        elif p.get("experiment") in ("E6", "E7"):
            from .panel import panel_rows

            runs.extend(panel_rows(path, p, targets, data, truth))
        else:
            runs.append(live_row(path, p, targets))
    from .variability import variability

    caches = {
        r["cache_sha256"]
        for r in runs
        if r["experiment"] == "E6" and r["variant"] in ("cheap-only", "ours-10", "ours-full")
    }
    if len(caches) > 1:
        raise ValueError("E6 verification and cheap-only must use the same classification pass")
    for r in runs:
        selected = [q for q in r["queries"] if q["query_id"] in panel.IDS]
        r["panel"] = macro(selected) if len(selected) == len(panel.IDS) else None
    result = dict(
        pricing=PRICING_VERSION,
        coefficients=PRICES,
        rescored=data is not None,
        runs=runs,
        variability=variability(runs),
    )
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    write_new(out / "comparison.json", result)
    write_tables(out, runs, result["variability"])
    return result
