"""Single-writer, atomic batch checkpoints. Preserve all attempts across Slurm allocations."""

from __future__ import annotations

import json
import os
import random
import time
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from inference_cost import CostModel, summarize

from .inference import BATCH, perform, request_body


def utc():
    return datetime.now(timezone.utc).isoformat()


def save(path, obj, *, lines=False):
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        if lines:
            for row in obj:
                f.write(json.dumps(row, allow_nan=False) + "\n")
        else:
            json.dump(obj, f, indent=2, allow_nan=False)
            f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def read(path):
    return json.loads(path.read_bytes())


@contextmanager
def exclusive(root: Path):
    root.mkdir(exist_ok=True, parents=True)
    with (root / ".lock").open("a+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt

                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"Cannot acquire E1 output lock in {root}") from exc
        yield


def _cost(attempt, rates):
    usage = attempt.get("usage")
    if not isinstance(usage, dict):
        usage = {}
    # vLLM reports cached tokens as a subset of prompt_tokens. No deduction or extra charge.
    return rates.account(
        input_tokens=usage.get("prompt_tokens"),
        output_tokens=usage.get("completion_tokens"),
        latency_seconds=attempt.get("latency_seconds"),
    )


def batch(path, run_id, settings, endpoint, seed, number, chunk, *, rates=None):
    rates = rates or CostModel.resolve(settings.model)
    identity = dict(run_id=run_id, seed=seed, batch=number, ids=[q.idx for q in chunk])
    state = read(path) if path.exists() else dict(identity=identity, attempts=[], rows=None)
    if state["identity"] != identity:
        raise ValueError(f"Checkpoint mismatch in {path}")
    attempts = state["attempts"]
    for index, attempt in enumerate(attempts, 1):
        if attempt["attempt"] != index or attempt.get("cost") != _cost(attempt, rates):
            raise ValueError(f"Inconsistent attempt number or cost in {path}")
    if state["rows"] is not None:
        if [r["idx"] for r in state["rows"]] != identity["ids"]:
            raise ValueError(f"Damaged rows in {path}")
        return state
    if attempts and attempts[-1]["outcome"] == "in_flight":
        attempts[-1].update(outcome="interrupted", error="Completion unknown after interruption")
    reason = "resume" if attempts else "initial"
    invalid = sum(a["outcome"] == "invalid" for a in attempts)
    transient = 0
    while True:
        body = request_body(settings, chunk, seed, number, invalid)
        attempt = dict(
            attempt=len(attempts) + 1,
            reason=reason,
            validation_try=invalid,
            job_id=os.getenv("SLURM_JOB_ID"),
            started_utc=utc(),
            endpoint=endpoint,
            request=body,
            outcome="in_flight",
            usage=None,
        )
        attempt["cost"] = _cost(attempt, rates)
        attempts.append(attempt)
        save(path, state)
        start = time.perf_counter()
        rows = perform(attempt, chunk, settings.timeout)
        attempt["classification_seconds"] = time.perf_counter() - start
        attempt["finished_utc"] = utc()
        attempt["cost"] = _cost(attempt, rates)
        outcome = attempt["outcome"]
        if outcome == "invalid":
            invalid += 1
            if invalid > settings.retries:
                rows = [
                    dict(idx=q.idx, label=None, confidence=0.0, error=attempt["error"]) for q in chunk
                ]
        if rows is not None:
            state["rows"] = [
                dict(row, batch=number, attempt=attempt["attempt"], seed=seed, request_seed=body["seed"])
                for row in rows
            ]
            save(path, state)
            return state
        save(path, state)
        if outcome == "invalid":
            transient = 0
            reason = "validation_retry"
        elif outcome == "transient" and transient < settings.api_retries:
            # Same transient status set and jittered exponential backoff as the original classifier.
            delay = min(60, 2 * 2**transient) * (0.5 + random.random())
            tick = time.perf_counter()
            time.sleep(delay)
            attempt["backoff_seconds"] = time.perf_counter() - tick
            transient += 1
            reason = "api_retry"
        else:
            raise RuntimeError(
                f"{path}: {attempt['error']}. Batch incomplete. Resume with the same settings."
            )


def usage_summary(attempts):
    result = {}
    for column in ("prompt_tokens", "completion_tokens", "total_tokens"):
        values = []
        for a in attempts:
            info = a.get("usage")
            value = info.get(column) if isinstance(info, dict) else None
            if type(value) is int and value >= 0 and (column != "total_tokens" or value):
                values.append(value)
        result[column] = dict(
            known_sum=sum(values),
            missing_attempts=len(attempts) - len(values),
            total=sum(values) if len(values) == len(attempts) else None,
        )
    return result


def classify_pass(directory, run_id, settings, endpoint, seed, inputs, rates):
    traces = directory / "batches"
    traces.mkdir(exist_ok=True, parents=True)
    rows, attempts = [], []
    for number, offset in enumerate(range(0, len(inputs), BATCH)):
        path = traces / f"{number:02d}.json"
        state = batch(
            path, run_id, settings, endpoint, seed, number, inputs[offset : offset + BATCH], rates=rates
        )
        rows.extend(state["rows"])
        attempts.extend(state["attempts"])
        print(
            f"seed={seed} batch={number + 1} records={len(rows)}/{len(inputs)} "
            f"attempts={len(state['attempts'])} outcome={state['attempts'][-1]['outcome']}",
            flush=True,
        )
    save(directory / "labels.jsonl", rows, lines=True)
    backoff = sum(a.get("backoff_seconds", 0) for a in attempts)
    # Rebuild once from the ordered checkpoints, never from running totals or per-record rows.
    calls = [a["cost"] for a in attempts]
    stats = dict(
        seed=seed,
        records=len(rows),
        attempts=len(attempts),
        retries=sum(a["reason"] != "initial" for a in attempts),
        attempts_by_reason=dict(Counter(a["reason"] for a in attempts)),
        outcomes=dict(Counter(a["outcome"] for a in attempts)),
        token_usage=usage_summary(attempts),
        cost=summarize(calls),
        api_seconds=sum(a.get("latency_seconds", 0) for a in attempts),
        backoff_seconds=backoff,
        classification_seconds=sum(a.get("classification_seconds", 0) for a in attempts) + backoff,
        interrupted_attempts=sum(a["outcome"] == "interrupted" for a in attempts),
    )
    return rows, stats, calls
