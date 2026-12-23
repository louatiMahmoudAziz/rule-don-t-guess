"""Read sealed journals for reporting or continuation, without modifying their sources."""

import hashlib
import json
from pathlib import Path

from e0.protocol import load
from e1 import benchmark
from e3.audit import read_attempts
from e3.calls import accounting
from e3.__main__ import QUERIES
from inference_cost import DEFAULT_COEFFICIENTS, PRICING_VERSION
from oolong_pairs.records import FAIL, LABELS

ROOT = Path(__file__).resolve().parents[1]
PRICES = {k: list(v) for k, v in DEFAULT_COEFFICIENTS.items()}
ALL = tuple(range(1, 21))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


# Previous shared runner hashes at 620b9a6. The E5-E7 timeout migration
# changes only Direct/CodeAct deadline handling and adds independent modes.
# Keep historical cache/reuse evidence valid without ignoring arbitrary edits.
_PRE_TIMEOUT_HASHES = {
    "baselines/chat.py": "3687e34c8c0cc60de81aff7102881b8bd81dde247e847938c74000dbc985dd48",
    "baselines/runner.py": "5048608dc359120b76f26c5d0665ae23b12d4360368a443cec9ee4a77c7f800f",
    "baselines/evidence.py": "2d7cdf004e3bf8c51ec9b51c2c2f215ec2ef51005f11c73086397d0ad8e786c0",
    "e6/runner.py": "a7426dc26e6b89175705e1492e820c2a9ce586511cc30a63df0a0f357730857e",
}
_TIMEOUT_ADDITIONS = {"e5/retry_direct.py", "e5/diagnostic.py"}


def compatible_sources(old, new):
    """Accept identical hashes or the exact documented timeout migration."""
    if old == new:
        return True
    if not isinstance(old, dict) or not isinstance(new, dict):
        return False
    if old.keys() - new.keys() or new.keys() - old.keys() - _TIMEOUT_ADDITIONS:
        return False
    approved = load(ROOT / "TIMEOUT_SOURCE_MIGRATION.json")
    for path, digest in new.items():
        if path in old and old[path] == digest:
            continue
        if path in old and old[path] != _PRE_TIMEOUT_HASHES.get(path):
            return False
        if path not in old and path not in _TIMEOUT_ADDITIONS:
            return False
        if approved.get(path) != digest:
            return False
    return True


def check_protocol(p):
    if (
        p["context_sha256"] != benchmark.CONTEXT_SHA
        or p["official_sha256"] != benchmark.PAIRS_SHA
        or p["context_length"] != benchmark.CONTEXT
        or p["window"] != benchmark.WINDOW
        or p["price_version"] != PRICING_VERSION
        or p["coefficients"] != PRICES
    ):
        raise ValueError("Incompatible benchmark or frozen tariffs")


def events(path):
    with path.open(encoding="utf8") as stream:
        for line in stream:
            yield json.loads(line)


def read_query(path, settings):
    attempts = list(read_attempts(path))
    if any(c["interrupted"] or c["model"] != settings[c["role"]] for c in attempts):
        raise ValueError(f"Interrupted or inconsistent requests in {path}")
    end = None
    for event in events(path):
        if end is not None:
            raise ValueError(f"Data after query_end in {path}")
        if event["event"] == "query_end":
            end = {k: v for k, v in event.items() if k not in ("event", "utc")}
    if (
        end is None
        or end["usage"] != accounting(attempts)
        or end["status"] not in ("submitted", "fallback", "failed", "limit")
    ):
        raise ValueError(f"Incomplete or inconsistent journal {path}")
    return end, attempts


def read_cache(folder, meta):
    check_protocol(meta)
    path = folder / "shared.jsonl"
    settings = meta["settings"]
    if (
        meta["experiment"] != "E5-cache"
        or settings["root"] != "Qwen3-4B"
        or meta["trace_sha256"] != sha(path)
    ):
        raise ValueError("Incompatible or modified cheap cache")
    calls = list(read_attempts(path))
    rows = []
    for event in events(path):
        if event["event"] == "labels":
            rows.extend(event["rows"])
    if (
        any(c["model"] != settings["root"] or c["interrupted"] for c in calls)
        or not calls
        or accounting(calls) != meta["usage"]
        or benchmark.digest(rows) != meta["labels_sha256"]
        or [r["idx"] for r in rows] != list(range(benchmark.COUNT))
        or any(r["label"] not in (*LABELS, FAIL) or not 0 <= r["confidence"] <= 1 for r in rows)
    ):
        raise ValueError("Incomplete cheap cache")
    return rows, calls


def compatible(folder, protocol, context, questions):
    """Only four sealed trajectories from the identical condition may be carried forward."""
    old = load(folder / "protocol.json")
    check_protocol(old)
    rlm = protocol["variant"] == "rlm"

    def scientific(cfg):
        return {k: v for k, v in cfg.items() if k not in ("root_port", "recursive_port")}

    if (
        old["experiment"] != ("E3" if rlm else "E4")
        or old["queries"] != list(QUERIES)
        or (not rlm and old["variant"] != protocol["variant"])
        or old["rlms"] != protocol["rlms"]
        or scientific(old["settings"]) != scientific(protocol["settings"])
        or old["server"] != protocol["server"]
    ):
        raise ValueError("Incompatible prior run settings")
    if rlm:
        files = {p.name: sha(p) for p in [*(ROOT / "e3").glob("*.py"), ROOT / "inference_cost.py"]}
    else:
        files = protocol["sources"]
    if not compatible_sources(old["sources"], files):
        raise ValueError("Incompatible prior sources")
    summary = load(folder / "summary.json")
    if summary["variant"] != (old["settings"]["variant"] if rlm else old["variant"]) or [
        q["query_id"] for q in summary["queries"]
    ] != list(QUERIES):
        raise ValueError("Expected four completed trajectories")
    result = {}
    for row in summary["queries"]:
        qid = row["query_id"]
        path = folder / f"q{qid:02d}.jsonl"
        end, attempts = read_query(path, old["settings"])
        task = next(events(path))
        if (
            task["event"] != "task"
            or task["context"] != context
            or task["question"] != questions[qid]
            or (not rlm and summary["traces"][path.name] != sha(path))
            or end != {k: v for k, v in row.items() if k not in ("pairs", "query_id")}
        ):
            raise ValueError("Inconsistent prior trajectory")
        result[qid] = (end, attempts, sha(path))
    if summary["usage"] != accounting([a for _, attempts, _ in result.values() for a in attempts]):
        raise ValueError("Prior run accounting mismatch")
    return result
