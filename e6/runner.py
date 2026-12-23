"""One 32K comparison condition or two fresh 16K repetitions of a fixed agent."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import os
from pathlib import Path
from statistics import mean
import time

from baselines import runner as base
from baselines.chat import Chat
from baselines.evidence import ROOT, PRICES, compatible_sources, events, sha
from baselines.labels import map_labels
from e0.protocol import load, write_new
from e1 import benchmark
from e3.__main__ import probe, score
from e3.audit import read_attempts
from e3.calls import Config, accounting, emit
from e5.methods import OURS
from inference_cost import PRICING_VERSION
from oolong_pairs import scorer, records
from . import panel

PASSES = ("cheap-only", "strong-only")
AGENTS = ("rlm", "codeact")
VARIANTS = {"E6": (*PASSES, *OURS, *AGENTS), "E7": AGENTS}


def config(
    name, variant, *, root_port=8100, recursive_port=8101, context_limit=None, request_seconds=None
):
    if variant not in VARIANTS[name]:
        raise ValueError("Unexpected condition")
    window = 40960 if (name, variant) == ("E6", "codeact") else Config.context_limit
    if context_limit is not None and context_limit != window:
        raise ValueError(f"Expected a {window} token window for {name} {variant}")
    c = Config(
        root="Qwen3-4B" if variant == "cheap-only" else "Qwen3-32B",
        root_port=root_port,
        recursive_port=recursive_port,
        context_limit=window,
    )
    if variant == "codeact":
        c = replace(
            c, request_seconds=base.LONG_REQUEST_SECONDS if request_seconds is None else request_seconds
        )
    elif request_seconds not in (None, c.request_seconds):
        raise ValueError("The E6/E7 timeout override is only available for CodeAct")
    return replace(c, iterations=20, repl_seconds=120) if variant == "codeact" else c


def schedule(name):
    repetitions = {"E6": (1,), "E7": (2, 3)}[name]
    return [dict(repetition=i, seed=panel.SEEDS[i - 1]) for i in repetitions]


def deployment(cfg):
    return "codeact-40960" if cfg.context_limit == 40960 else "standard"


def metadata(name, variant, cfg):
    p = base.protocol(name, variant, cfg)
    p.update(
        panel.pins(name),
        queries=list(panel.IDS),
        selection=panel.selection(),
        schedule=schedule(name),
        deployment=deployment(cfg),
        window_deviation=window_deviation(cfg),
        panel_sources={
            f.relative_to(ROOT).as_posix(): sha(f)
            for package in ("e6", "e7")
            for f in (ROOT / package).glob("*.py")
        },
    )
    for path in (
        "slurm/baselines.sh",
        "slurm/e6.slurm",
        "slurm/e6-rlm.slurm",
        "slurm/e7.slurm",
        "slurm/e7-rlm.slurm",
    ):
        p["panel_sources"][path] = sha(ROOT / path)
    validate(p)
    return p


def window_deviation(cfg):
    if cfg.context_limit == 40960:
        return dict(
            previous=32768,
            current=40960,
            reason="Full 32K CodeAct prompt plus unchanged 8192 output allowance",
        )
    return None


def validate(p):
    name, variant = p["experiment"], p["variant"]
    c = p["settings"]
    expected = config(
        name,
        variant,
        root_port=c["root_port"],
        recursive_port=c["recursive_port"],
        context_limit=c["context_limit"],
        request_seconds=c["request_seconds"],
    )
    if (
        c != asdict(expected)
        or p["price_version"] != PRICING_VERSION
        or p["coefficients"] != PRICES
        or p["selection"] != panel.selection()
        or p["queries"] != list(panel.IDS)
        or p["schedule"] != schedule(name)
        or p["semantics"] != asdict(benchmark.SEMANTICS)
        or p["sampling"] != dict(temperature=0.7, top_p=1.0, enable_thinking=False)
        or p["rlms"] != ("0.1.3" if variant == "rlm" else None)
        or p["deployment"] != deployment(expected)
        or p["window_deviation"] != window_deviation(expected)
        or p["frozen_harness"] != "e251412ab7f1"
        or any(p[k] != v for k, v in panel.pins(name).items())
    ):
        raise ValueError("Incompatible panel, model, tariff or benchmark")


def classifier(out, cfg, rows, p):
    tic = time.monotonic()
    with (out / "shared.jsonl").open("x", encoding="utf8") as trace:
        chat = Chat(cfg, trace)
        labels = map_labels(chat, rows)
    cache = dict(
        protocol=p,
        trace_sha256=sha(out / "shared.jsonl"),
        labels_sha256=benchmark.digest(labels),
        usage=accounting(chat.records),
        latency_seconds=time.monotonic() - tic,
    )
    write_new(out / "cache.json", cache)
    return cache


def read_labels(folder, cache, p):
    """Replay only 32K evidence, including attempts rejected by the classifier."""
    source = cache["protocol"]
    validate(source)
    expected = p["variant"] if p["variant"] in PASSES else "cheap-only"
    path = folder / "shared.jsonl"
    if (
        source["experiment"] != "E6"
        or source["variant"] != expected
        or not compatible_sources(source["sources"], p["sources"])
        or not compatible_sources(source["panel_sources"], p["panel_sources"])
        or any(p[k] != source[k] for k in ("sampling", "frozen_harness"))
        or cache["trace_sha256"] != sha(path)
    ):
        raise ValueError("Incompatible or modified 32K classification pass")
    calls = list(read_attempts(path))
    labels = [row for e in events(path) if e["event"] == "labels" for row in e["rows"]]
    if (
        not calls
        or any(
            c["interrupted"] or c["role"] != "root" or c["model"] != source["settings"]["root"]
            for c in calls
        )
        or accounting(calls) != cache["usage"]
        or benchmark.digest(labels) != cache["labels_sha256"]
        or [r["idx"] for r in labels] != list(range(panel.COUNT))
        or any(
            r["label"] not in (*records.LABELS, records.FAIL) or not 0 <= r["confidence"] <= 1
            for r in labels
        )
    ):
        raise ValueError("Incomplete 32K classification evidence")
    return labels, calls


def deterministic(trace, qid, question, rows, labels, cache, variant):
    tic = time.monotonic()
    emit(
        trace,
        "task",
        query_id=qid,
        question=question,
        variant=variant,
        labels_sha256=cache["labels_sha256"],
    )
    pairs = panel.answer(qid, rows, [r["label"] for r in labels])
    result = dict(
        status="submitted",
        method=variant,
        error=None,
        answer="\n".join(scorer.format_pairs(pairs)),
        latency_seconds=time.monotonic() - tic,
        usage=accounting([]),
        details=dict(predicate_supplied=True),
    )
    emit(trace, "query_end", **result)
    return result, []


def experiment(name, variant, cfg, data, out, *, cache=None, check=False):
    p = metadata(name, variant, cfg)
    context, rows, questions = panel.inputs(data, name)
    if (variant in OURS) != (cache is not None):
        raise ValueError("Only the verification arms require --cache from E6 cheap-only")
    shared, labels, meta = [], None, None
    if cache:
        meta = load(cache / "cache.json")
        labels, shared = read_labels(cache, meta, p)
        if out and out.resolve().is_relative_to(cache.resolve()):
            raise ValueError("Write outside the original cache")
    if check:
        if name == "E6":
            panel.references(data)
        else:
            benchmark.references(data)
        return
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    if cache:
        base.copy_trace(cache / "shared.jsonl", out, meta["trace_sha256"])
        write_new(out / "cache.json", meta)
        p["cache_sha256"] = sha(out / "cache.json")
    write_new(out / "protocol.json", p)
    if variant in PASSES:
        meta = classifier(out, cfg, rows, p)
        labels, shared = read_labels(out, meta, p)
    repetitions, attempts = [], []
    for spec in p["schedule"]:
        folder = out / f"rep-{spec['repetition']:02d}"
        folder.mkdir()
        settings = replace(cfg, seed=spec["seed"])
        results, local = [], []
        for qid in panel.IDS:
            with (folder / f"q{qid:02d}.jsonl").open("x", encoding="utf8") as trace:
                if variant in PASSES:
                    result, calls = deterministic(
                        trace, qid, questions[qid], rows, labels, meta, variant
                    )
                else:
                    result, calls = base.run_query(
                        settings, variant, qid, context, rows, questions[qid], trace, labels
                    )
            results.append(dict(query_id=qid, **result))
            local.extend(calls)
            print(f"{name} {variant} seed={spec['seed']} q{qid:02d} {result['status']}", flush=True)
        attempts.extend(local)
        repetitions.append(dict(**spec, queries=results, usage=accounting(shared + local)))
    # All inference journals must be sealed before consulting the reference sets.
    if name == "E6":
        truth, targets = panel.references(data)
    else:
        targets = benchmark.references(data)[3]
    for rep in repetitions:
        for row in rep["queries"]:
            row["pairs"] = score(row, targets[row["query_id"]])
        rep["mean_f1"] = mean(q["pairs"]["f1"] for q in rep["queries"])
    report = dict(
        experiment=name,
        variant=variant,
        repetitions=repetitions,
        failures=sum(q["status"] in ("failed", "limit") for r in repetitions for q in r["queries"]),
        usage=accounting(shared + attempts),
        shared_usage=accounting(shared),
        new_usage=accounting(attempts if cache else shared + attempts),
        traces=hashes(out),
    )
    if variant == "codeact":
        report.update(base.failure_counts(q for rep in repetitions for q in rep["queries"]))
    if labels is not None:
        report["classification_accuracy"] = sum(
            row["label"] == gold for row, gold in zip(labels, truth, strict=True)
        ) / len(rows)
        report["failed_records"] = sum(row["label"] == records.FAIL for row in labels)
    write_new(out / "summary.json", report)
    return report


def hashes(root):
    files = [root / "protocol.json", *root.rglob("*.jsonl")]
    if (root / "cache.json").is_file():
        files.append(root / "cache.json")
    return {f.relative_to(root).as_posix(): sha(f) for f in files}


def main(name):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=VARIANTS[name], required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--root")
    parser.add_argument("--recursive", default=Config.recursive)
    parser.add_argument("--root-port", type=int, default=Config.root_port)
    parser.add_argument("--recursive-port", type=int, default=Config.recursive_port)
    parser.add_argument("--context-limit", type=int)
    parser.add_argument("--request-seconds", type=int)
    parser.add_argument("--diagnostic-query", type=int, help="Run one independent CodeAct query")
    parser.add_argument("--diagnostic-repetition", type=int, help="Repetition for a CodeAct diagnostic")
    args = parser.parse_args()
    if args.diagnostic_query is not None and (args.variant != "codeact" or args.cache):
        parser.error("--diagnostic-query requires CodeAct without cache")
    if args.diagnostic_repetition is not None and args.diagnostic_query is None:
        parser.error("--diagnostic-repetition requires --diagnostic-query")
    offline = args.probe or args.check
    if not offline and (
        not args.out or not os.getenv("SLURM_JOB_ID") or not os.getenv("SLURMD_NODENAME")
    ):
        parser.error("Submit through Slurm with a fresh --out")
    try:
        cfg = config(
            name,
            args.variant,
            root_port=args.root_port,
            recursive_port=args.recursive_port,
            context_limit=args.context_limit,
            request_seconds=args.request_seconds,
        )
        if args.root not in (None, cfg.root) or args.recursive != cfg.recursive:
            raise ValueError("Unexpected served model")
        if name == "E6" and args.variant == "codeact":
            print(
                "E6 CodeAct uses 40960 instead of 32768. Later turns may exceed the window.", flush=True
            )
            if args.probe or not offline:
                local = load(Path(os.environ["E3_ROOT_PATH"]) / "config.json")
                if local["max_position_embeddings"] < cfg.context_limit:
                    raise ValueError("Local Qwen3-32B model lacks the required 40960 window")
        os.umask(0o077)
        if args.variant in AGENTS and (args.probe or not offline):
            probe(cfg)
        if args.diagnostic_query is not None:
            from e5.diagnostic import experiment as diagnostic_experiment

            report = diagnostic_experiment(
                name,
                cfg,
                args.data,
                args.out,
                query_id=args.diagnostic_query,
                repetition=args.diagnostic_repetition,
                check=offline,
            )
        else:
            report = experiment(
                name, args.variant, cfg, args.data, args.out, cache=args.cache, check=offline
            )
        if offline:
            print(name, args.variant, "checked IDs", panel.IDS)
        elif report["failures"]:
            parser.exit(2, "Failures or limits retained. Check summary.json.\n")
    except (OSError, ImportError, RuntimeError, KeyError, ValueError) as exc:
        parser.error(str(exc))
