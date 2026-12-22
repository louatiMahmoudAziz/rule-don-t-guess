"""Fresh, one-condition output directories. Score only after all queries have finished."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import hashlib
from importlib.metadata import version
import os
from pathlib import Path
import platform
from statistics import mean
import time
import traceback

from e0.protocol import load, utc, write_new
from e1 import benchmark
from e3.__main__ import QUERIES, probe, score
from e3.calls import Config, Limit, accounting, emit, preset
from e4 import methods as lam
from e5 import methods as comparison
from inference_cost import PRICING_VERSION
from .chat import Chat
from .evidence import ALL, PRICES, ROOT, compatible, read_cache, sha
from .labels import map_labels

E5_VARIANTS = ("direct", "codeact", "rlm", "cheap-cache", *comparison.OURS, *lam.VARIANTS)


def inputs(data):
    ctx = benchmark._context(data)
    return (
        ctx["text"],
        benchmark._unlabeled(ctx),
        {int(q["id"]): q["question"] for q in benchmark._official(data)},
    )


def protocol(experiment, variant, cfg):
    frozen = load(ROOT / "HARNESS_FROZEN.json")
    fingerprint = hashlib.sha256(b"".join((ROOT / f).read_bytes() for f in frozen["files"])).hexdigest()[
        :12
    ]
    if fingerprint != frozen["harness_version"] or fingerprint != "e251412ab7f1":
        raise ValueError("Frozen pilot mismatch")
    files = [ROOT / "inference_cost.py", *(ROOT / f for f in frozen["files"])]
    for directory in ("e0", "e1", "e3", "e4", "e5", "baselines", "oolong_pairs"):
        files.extend((ROOT / directory).glob("*.py"))
    if variant == "cheap-cache":
        experiment = "E5-cache"
    return dict(
        experiment=experiment,
        variant=variant,
        created=utc(),
        settings=asdict(cfg),
        queries=list(QUERIES if experiment == "E4" else ALL) if experiment != "E5-cache" else [],
        context_length=benchmark.CONTEXT,
        window=benchmark.WINDOW,
        context_sha256=benchmark.CONTEXT_SHA,
        official_sha256=benchmark.PAIRS_SHA,
        semantics=asdict(benchmark.SEMANTICS),
        price_version=PRICING_VERSION,
        coefficients=PRICES,
        rlms=version("rlms") if variant in ("public", "forced-qa", "rlm") else None,
        python=platform.python_version(),
        host=platform.node(),
        job=os.getenv("SLURM_JOB_ID"),
        server={k: os.getenv(k) for k in ("E3_ROOT_PATH", "E3_RECURSIVE_PATH", "E3_VLLM_VERSION")},
        sampling=dict(temperature=0.7, top_p=1.0, enable_thinking=False),
        frozen_harness=fingerprint,
        sources={p.relative_to(ROOT).as_posix(): sha(p) for p in files},
    )


def run_query(cfg, variant, qid, context, records, question, trace, cheap=None):
    if variant == "rlm":
        from e3.controller import run_query as rlm

        return rlm(cfg, context, question, trace)
    chat = Chat(cfg, trace)
    emit(trace, "task", context=context, question=question, query_id=qid, variant=variant)
    answer, details, error, status = "", {}, None, "submitted"
    try:
        if variant in ("public", "forced-qa"):
            answer, details = lam.public(chat, context, question, variant == "forced-qa")
        elif variant == "pairwise":
            answer, details = lam.pairwise(chat, records, qid)
        elif variant == "direct":
            answer = chat.ask("direct", context + "\n" + question)
        elif variant == "codeact":
            answer, details = comparison.codeact(chat, context, question)
        elif variant in comparison.OURS:
            answer, details = comparison.ours(chat, records, question, cheap, variant)
        else:
            raise ValueError("Unknown condition")
        chat.remaining()
    except Exception as exc:
        answer = ""
        status = "limit" if isinstance(exc, Limit) else "failed"
        error = f"{type(exc).__name__}: {exc}"
        emit(trace, "exception", error=error, traceback=traceback.format_exc())
    result = dict(
        status=status,
        error=error,
        answer=answer,
        method=variant,
        details=details,
        latency_seconds=time.monotonic() - chat.start,
        usage=accounting(chat.records),
    )
    emit(trace, "query_end", **result)
    return result, chat.records


def copy_trace(path, out, expected):
    with (out / path.name).open("xb") as stream:
        stream.write(path.read_bytes())
    if sha(out / path.name) != expected:
        raise ValueError("Source trace changed during copy")


def experiment(name, variant, cfg, data, out, *, cache=None, reuse=None, check=False):
    context, records, questions = inputs(data)
    p = protocol(name, variant, cfg)
    if p["rlms"] not in (None, "0.1.3"):
        raise ValueError("Expected rlms==0.1.3")
    if name == "E4" and variant not in lam.VARIANTS or name == "E5" and variant not in E5_VARIANTS:
        raise ValueError("Invalid variant")
    if (variant in comparison.OURS) != (cache is not None):
        raise ValueError("Only ours-10 and ours-full require --cache")
    if variant == "cheap-cache" and cfg.root != "Qwen3-4B":
        raise ValueError("The shared cheap classifier requires Qwen3-4B")
    prior = {}
    cheap, shared = None, []
    if cache:
        meta = load(cache / "cache.json")
        cheap, shared = read_cache(cache, meta)
        if meta["sources"] != p["sources"] or meta["settings"]["seed"] != cfg.seed:
            raise ValueError("Cache sources or seed differ")
        p["cache"] = meta
    if reuse:
        if name != "E5" or variant not in ("rlm", *lam.VARIANTS):
            raise ValueError("Only E5 RLM or λ-RLM can reuse a four-query run")
        prior = compatible(reuse, p, context, questions)
        p["reused"] = dict(
            protocol_sha256=sha(reuse / "protocol.json"), traces={str(q): x[2] for q, x in prior.items()}
        )
    if check:
        benchmark.references(data)
        return
    if any(source and out.resolve().is_relative_to(source.resolve()) for source in (cache, reuse)):
        raise ValueError("Use an output directory outside the source run")
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    write_new(out / "protocol.json", p)
    if variant == "cheap-cache":
        path = out / "shared.jsonl"
        with path.open("x", encoding="utf8") as trace:
            chat = Chat(cfg, trace)
            rows = map_labels(chat, records)
        meta = dict(
            **p,
            trace_sha256=sha(path),
            labels_sha256=benchmark.digest(rows),
            usage=accounting(chat.records),
            latency_seconds=time.monotonic() - chat.start,
        )
        write_new(out / "cache.json", meta)
        read_cache(out, meta)
        return dict(failures=0)
    if cache:
        copy_trace(cache / "shared.jsonl", out, meta["trace_sha256"])
    attempts, fresh, rows = [], [], []
    for qid in p["queries"]:
        path = out / f"q{qid:02d}.jsonl"
        if qid in prior:
            result, calls, expected = prior[qid]
            copy_trace(reuse / path.name, out, expected)
        else:
            with path.open("x", encoding="utf8") as trace:
                result, calls = run_query(
                    cfg, variant, qid, context, records, questions[qid], trace, cheap
                )
            fresh.extend(calls)
        rows.append(dict(query_id=qid, **result))
        attempts.extend(calls)
        print(f"Q{qid:02d} {result['status']}, {len(calls)} attempts, reused={qid in prior}", flush=True)
    targets = benchmark.references(data)[3]
    for row in rows:
        row["pairs"] = score(row, targets[row["query_id"]])
    report = dict(
        variant=variant,
        queries=rows,
        usage=accounting(shared + attempts),
        shared_usage=accounting(shared),
        new_usage=accounting(fresh),
        mean_f1=mean(r["pairs"]["f1"] for r in rows),
        failures=sum(r["status"] in ("failed", "limit") for r in rows),
        traces={f.name: sha(f) for f in out.glob("*.jsonl")},
    )
    write_new(out / "summary.json", report)
    return report


def main(name):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--variant", required=True, choices=lam.VARIANTS if name == "E4" else E5_VARIANTS
    )
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--probe", action="store_true")
    if name == "E5":
        parser.add_argument("--cache", type=Path)
        parser.add_argument("--reuse", type=Path)
        parser.add_argument(
            "--rlm-condition", choices=("pilot", "relaxed", "paper-adapted"), default="relaxed"
        )
    for k, v in asdict(Config()).items():
        if k != "variant":
            parser.add_argument("--" + k.replace("_", "-"), type=type(v), default=argparse.SUPPRESS)
    args = vars(parser.parse_args())
    variant, data, out = args.pop("variant"), args.pop("data"), args.pop("out")
    check, do_probe = args.pop("check"), args.pop("probe")
    cache, reuse = args.pop("cache", None), args.pop("reuse", None)
    condition = args.pop("rlm_condition", "relaxed")
    if variant != "rlm" and condition != "relaxed":
        parser.error("--rlm-condition requires rlm")
    if variant == "codeact":
        args.setdefault("iterations", 20)
        args.setdefault("repl_seconds", 120)
    if variant == "cheap-cache":
        args.setdefault("root", "Qwen3-4B")
    try:
        cfg = replace(preset(condition), **args)
        if not (check or do_probe):
            if not os.getenv("SLURM_JOB_ID") or not os.getenv("SLURMD_NODENAME") or out is None:
                parser.error("Use sbatch on a Slurm compute node and supply --out")
            os.umask(0o077)
        if (do_probe or not check) and variant in ("rlm", "codeact"):
            probe(cfg)
        result = experiment(
            name, variant, cfg, data, out, cache=cache, reuse=reuse, check=check or do_probe
        )
        if check or do_probe:
            print(name, variant, "preflight passed")
        elif result["failures"]:
            parser.exit(2, "Some queries failed or hit limits. Inspect summary.json.\n")
    except (ValueError, KeyError, RuntimeError, OSError, ImportError) as exc:
        parser.error(str(exc))
