"""Paired E2 execution. Only the last, offline pass receives answer sets."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import hashlib
from pathlib import Path
import time
import traceback

from baselines.chat import Chat
from baselines.evidence import ALL, ROOT, compatible_sources, read_cache, sha
from baselines.runner import inputs, protocol, copy_trace
from e0.protocol import load, write_new
from e1 import benchmark
from e3.calls import Limit, accounting, emit
from e5.methods import interpret_question
from inference_cost import DEFAULT_COEFFICIENTS
from oolong_pairs.routes import OPS
from . import routes

ARMS = ("rule", "llm")


@dataclass(frozen=True)
class Design:
    seeds: tuple[int, int] = (101, 202)
    cap: int = 38

    def __post_init__(self):
        if (
            len(self.seeds) != 2
            or len(set(self.seeds)) != 2
            or any(type(s) is not int or not 0 <= s < 2**31 for s in self.seeds)
        ):
            raise ValueError("Expected two distinct nonnegative repetition seeds")
        if type(self.cap) is not int or not 0 <= self.cap <= benchmark.COUNT:
            raise ValueError("Invalid verification cap")


def schedule(design):
    for rep, seed in enumerate(design.seeds, 1):
        for qid in ALL:
            token = hashlib.sha256(f"e2:{seed}:{qid}".encode()).digest()
            yield dict(
                repetition=rep,
                seed=seed,
                query_id=qid,
                pair_seed=int.from_bytes(token[:4], "big") % 2**30,
                order=list(ARMS if (rep + qid) % 2 == 0 else reversed(ARMS)),
            )


def folder(root, pair):
    return root / f"rep-{pair['repetition']:02d}" / f"q{pair['query_id']:02d}"


def reserve_cache(meta, calls):
    # The frozen 4B input coefficient exceeds its output coefficient.
    window = meta["settings"]["context_limit"]
    worst = window * max(DEFAULT_COEFFICIENTS["Qwen3-4B"])
    tokens = units = 0
    for c in calls:
        if c["missing_usage"]:
            tokens += window
            units += max(worst, c["known_cost"])
        else:
            tokens += c["input_tokens"] + c["output_tokens"]
            units += c["normalized_cost"]
    return (len(calls), tokens, units)


def session(cfg, trace, reserved):
    calls, tokens, units = reserved
    if calls >= cfg.max_calls or tokens > cfg.max_tokens or units > cfg.max_cost:
        raise Limit("Shared work exhausts inference budget")
    chat = Chat(replace(cfg, max_calls=cfg.max_calls - calls), trace)
    chat.tokens, chat.units = tokens, units
    return chat


def trajectory(path, method, pair, cfg, reserved, run):
    with path.open("x", encoding="utf8") as trace:
        started = time.monotonic()
        emit(
            trace,
            "task",
            method=method,
            **pair,
            reserved=dict(zip(("calls", "tokens", "units"), reserved)),
        )
        chat = None
        stats = {}
        answer, error, status = "", None, "submitted"
        value = None
        try:
            chat = session(cfg, trace, reserved)
            value = run(chat, stats)
            answer = repr(value) if method == "interpret" else value
        except Exception as exc:
            status = "limit" if isinstance(exc, Limit) else "failed"
            error = f"{type(exc).__name__}: {exc}"
            emit(trace, "exception", error=error, traceback=traceback.format_exc())
        attempts = chat.records if chat else []
        emit(
            trace,
            "query_end",
            method=method,
            status=status,
            answer=answer,
            error=error,
            details=stats,
            latency_seconds=time.monotonic() - started,
            usage=accounting(attempts),
        )
        after = (reserved[0] + len(attempts), chat.tokens, chat.units) if chat else reserved
    return value, after, status


def run_pair(root, pair, cfg, records, cheap, question, cap, reserved):
    cfg = replace(cfg, seed=pair["pair_seed"])
    where = folder(root, pair)
    where.mkdir(mode=0o700, parents=True)
    predicate, spent, shared_status = trajectory(
        where / "interpret.jsonl",
        "interpret",
        pair,
        cfg,
        reserved,
        lambda chat, _: interpret_question(chat, question),
    )
    for arm in pair["order"]:

        def execute(chat, stats):
            if predicate is None:
                failure = Limit if shared_status == "limit" else ValueError
                raise failure("Shared interpretation failed")
            return routes.run(chat, arm, records, cheap, predicate, cap, stats)

        _, _, status = trajectory(where / f"{arm}.jsonl", arm, pair, cfg, spent, execute)
        print(f"rep={pair['repetition']} q={pair['query_id']:02d} {arm} {status}", flush=True)


def experiment(cfg, data, out, cache, design=Design(), *, check=False):
    if cfg.root != "Qwen3-32B" or cfg.wall_seconds:
        raise ValueError("E2 uses Qwen3-32B with the shared token, cost and call ceilings")
    context, records, questions = inputs(data)
    p = protocol("E2", "paired", cfg)
    meta = load(cache / "cache.json")
    cheap, calls = read_cache(cache, meta)
    if not compatible_sources(meta["sources"], p["sources"]) or meta["semantics"] != p["semantics"]:
        raise ValueError("Incompatible E5 cache sources or semantics")
    reserved = reserve_cache(meta, calls)
    if reserved[0] >= cfg.max_calls or reserved[1] >= cfg.max_tokens or reserved[2] >= cfg.max_cost:
        raise ValueError("Initial cache already exhausts the budget")
    if check:
        return
    if out.resolve().is_relative_to(cache.resolve()):
        raise ValueError("Write outside the source cache")
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    copy_trace(cache / "shared.jsonl", out, meta["trace_sha256"])
    write_new(out / "inputs.json", dict(context=context, questions=questions))
    files = [*Path(__file__).parent.glob("*.py"), ROOT / "slurm/e2.slurm", ROOT / "slurm/baselines.sh"]
    p.update(
        design=asdict(design),
        schedule=list(schedule(design)),
        cache=meta,
        inputs_sha256=sha(out / "inputs.json"),
        templates=OPS,
        planner_prompt=routes.PROMPT,
        response_format=routes.FORMAT,
        plan_output=routes.PLAN_TOKENS,
        verify_batch=routes.VERIFY_BATCH,
        cache_reservation=reserved,
        e2_sources={f.relative_to(ROOT).as_posix(): sha(f) for f in files},
    )
    write_new(out / "protocol.json", p)
    for pair in p["schedule"]:
        run_pair(out, pair, cfg, records, cheap, questions[pair["query_id"]], design.cap, reserved)
    from .report import build

    report = build(out, load(out / "protocol.json"), benchmark.references(data)[3])
    write_new(out / "summary.json", report)
    return report
