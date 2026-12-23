"""Retry E5 Direct failures in a fresh directory while preserving all earlier attempts."""

from __future__ import annotations

from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
import json

from baselines import runner
from baselines.evidence import ALL, check_protocol, compatible_sources, events, read_query, sha
from e0.protocol import load, write_new
from e1 import benchmark
from e3.__main__ import score
from e3.audit import read_attempts
from e3.calls import accounting


def hashes(folder):
    names = {"protocol.json", "summary.json", *(f"q{i:02d}.jsonl" for i in ALL)}
    if any(p.name not in names for p in folder.glob("*.jsonl")):
        raise ValueError("Unexpected journal in Direct source")
    return {name: sha(folder / name) for name in sorted(names) if (folder / name).is_file()}


def verify_protocol(old, new):
    check_protocol(old)
    check_protocol(new)
    if (
        old["experiment"] != "E5"
        or old["variant"] != "direct"
        or old["queries"] != list(ALL)
        or "direct_retry" in old
        or old.get("diagnostic")
        or new["experiment"] != "E5"
        or new["variant"] != "direct"
        or new["queries"] != list(ALL)
    ):
        raise ValueError("Expected an original E5 Direct run (one retry layer is supported)")
    adjustable = {"root_port", "recursive_port", "request_seconds"}
    if (
        {k: v for k, v in old["settings"].items() if k not in adjustable}
        != {k: v for k, v in new["settings"].items() if k not in adjustable}
        or any(
            old[k] != new[k]
            for k in (
                "context_sha256",
                "official_sha256",
                "semantics",
                "frozen_harness",
                "price_version",
                "coefficients",
                "server",
                "sampling",
                "rlms",
            )
        )
        or not compatible_sources(old["sources"], new["sources"])
    ):
        raise ValueError("Direct retry settings or sources differ beyond request timeout and ports")


def _read_journal(path, settings, qid, *, allow_unsealed=False, context=None, question=None):
    """Keep an incomplete final line intact on disk. Audit the preceding complete events."""
    if not path.is_file():
        if allow_unsealed:
            return None, [], "not_started"
        raise ValueError(f"Missing selected journal for query {qid}")
    if allow_unsealed:
        raw = path.read_bytes()
        if raw and not raw.endswith(b"\n"):
            prefix, _, last = raw.rpartition(b"\n")
            try:
                json.loads(last)
            except (ValueError, UnicodeDecodeError):
                # A scheduler may have killed the process during its final write.
                # A preceding unmatched request has unknown usage. No guessed counts.
                with TemporaryDirectory() as temp:
                    complete = Path(temp) / path.name
                    complete.write_bytes(prefix + b"\n" if prefix else b"")
                    end, charges, status = _read_journal(
                        complete, settings, qid, allow_unsealed=True, context=context, question=question
                    )
                if end is not None:
                    raise ValueError(f"Unexpected partial line after query_end in {path}")
                return end, charges, status
    journal = list(events(path))
    if not journal:
        if allow_unsealed:
            return None, [], "interrupted"
        raise ValueError(f"Empty selected journal {path}")
    task = journal[0]
    if (
        task["event"] != "task"
        or task["query_id"] != qid
        or task["variant"] != "direct"
        or (context is not None and task["context"] != context)
        or (question is not None and task["question"] != question)
    ):
        raise ValueError(f"Inconsistent Direct task in {path}")
    expected_body = dict(
        model=settings["root"],
        messages=[dict(role="user", content=task["context"] + "\n" + task["question"])],
        max_tokens=settings["root_output"],
        temperature=0.7,
        top_p=1.0,
        seed=settings["seed"],
        chat_template_kwargs={"enable_thinking": False},
    )
    for entry in journal:
        if entry["event"] == "request" and (
            entry["body"] != expected_body
            or entry["role"] != "root"
            or not 0 < entry["timeout"] <= settings["request_seconds"]
            or (not settings["wall_seconds"] and entry["timeout"] != settings["request_seconds"])
        ):
            raise ValueError(f"Direct request differs from the original controls in {path}")
    if any(e["event"] == "query_end" for e in journal):
        end, charges = read_query(path, settings)
        return end, charges, end["status"]
    if not allow_unsealed:
        raise ValueError(f"Incomplete selected Direct journal {path}")
    return None, list(read_attempts(path)), "interrupted"


def original(folder, protocol, *, context=None, questions=None):
    """Replay the original evidence. A missing summary means the source was interrupted."""
    old = load(folder / "protocol.json")
    verify_protocol(old, protocol)
    files = hashes(folder)
    results, charges, statuses = {}, {}, {}
    summary = load(folder / "summary.json") if "summary.json" in files else None
    for qid in ALL:
        end, calls, status = _read_journal(
            folder / f"q{qid:02d}.jsonl",
            old["settings"],
            qid,
            allow_unsealed=summary is None,
            context=context,
            question=questions[qid] if questions else None,
        )
        results[qid] = end
        charges[qid] = calls
        statuses[str(qid)] = status
    if summary is not None:
        if (
            summary["variant"] != "direct"
            or [q["query_id"] for q in summary["queries"]] != list(ALL)
            or summary["traces"] != {name: h for name, h in files.items() if name.endswith(".jsonl")}
            or summary["usage"] != accounting([call for group in charges.values() for call in group])
            or summary["usage"] != summary["new_usage"]
            or summary["shared_usage"] != accounting([])
            or any(
                {k: v for k, v in item.items() if k not in ("query_id", "pairs")}
                != results[item["query_id"]]
                for item in summary["queries"]
            )
        ):
            raise ValueError("Original Direct summary disagrees with its journals or costs")
    return files, results, charges, statuses


def _selected_ids(statuses):
    carried = [qid for qid in ALL if statuses[str(qid)] in ("submitted", "fallback")]
    retried = [qid for qid in ALL if qid not in carried]
    return carried, retried


def read_retry(root, p, *, context=None, questions=None):
    """Replay final and original journals, preserving unknown usage on interrupted calls."""
    meta = p["direct_retry"]
    snapshot = root / "original"
    files, old_results, old_calls, statuses = original(snapshot, p, context=context, questions=questions)
    carried, retried = _selected_ids(statuses)
    if (
        meta["original_hashes"] != files
        or meta["original_status"] != statuses
        or meta["carried"] != carried
        or meta["retried"] != retried
        or not retried
    ):
        raise ValueError("Direct retry provenance disagrees with original evidence")
    old_settings = load(snapshot / "protocol.json")["settings"]
    results, fresh, selected = [], [], []
    for qid in ALL:
        path = root / f"q{qid:02d}.jsonl"
        was_carried = qid in carried
        if was_carried and sha(path) != files[path.name]:
            raise ValueError(f"Carried successful Direct journal modified: {path}")
        end, attempts, _ = _read_journal(
            path,
            old_settings if was_carried else p["settings"],
            qid,
            context=context,
            question=questions[qid] if questions else None,
        )
        if not was_carried:
            # The original journal may be missing or interrupted before the task was written.
            old_path = snapshot / path.name
            if old_path.is_file():
                with old_path.open("rb") as stream:
                    line = stream.readline()
                try:
                    old_task = json.loads(line)
                except (ValueError, UnicodeDecodeError):
                    old_task = None
                if old_task:
                    task = next(events(path))
                    if any(task[key] != old_task[key] for key in ("context", "question")):
                        raise ValueError(f"Direct retry task differs at query {qid}")
            fresh.extend(attempts)
        elif end != old_results[qid]:
            raise ValueError("Carried result differs from original")
        selected.extend(attempts)
        results.append((qid, end, attempts))
    original_attempts = [call for group in old_calls.values() for call in group]
    return results, original_attempts, fresh, selected, old_calls


def experiment(cfg, data, out, *, source, check=False):
    context, records, questions = runner.inputs(data)
    p = runner.protocol("E5", "direct", cfg)
    files, _, _, statuses = original(source, p, context=context, questions=questions)
    carried, retried = _selected_ids(statuses)
    if not retried:
        raise ValueError("Every original Direct query succeeded. No retry needed.")
    if out is not None and out.resolve().is_relative_to(source.resolve()):
        raise ValueError("Retry output must be outside the original run")
    if check:
        benchmark.references(data)
        return
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    snapshot = out / "original"
    snapshot.mkdir(mode=0o700)
    for name, expected in files.items():
        runner.copy_trace(source / name, snapshot, expected)
    if hashes(source) != files or hashes(snapshot) != files:
        raise ValueError("Original directory changed while taking a retry snapshot")
    p["direct_retry"] = dict(
        source=str(source.resolve()),
        original_hashes=files,
        original_status=statuses,
        carried=carried,
        retried=retried,
    )
    write_new(out / "protocol.json", p)
    for qid in ALL:
        path = out / f"q{qid:02d}.jsonl"
        if qid in carried:
            runner.copy_trace(snapshot / path.name, out, files[path.name])
            print(f"Q{qid:02d} reused successful original", flush=True)
        else:
            with path.open("x", encoding="utf8") as trace:
                result, attempts = runner.run_query(
                    cfg, "direct", qid, context, records, questions[qid], trace
                )
            print(f"Q{qid:02d} {result['status']}, {len(attempts)} fresh attempts", flush=True)
    results, earlier, fresh, selected, _ = read_retry(out, p, context=context, questions=questions)
    # Every journal is sealed before reference answers enter this process.
    targets = benchmark.references(data)[3]
    rows = [dict(query_id=qid, **end, pairs=score(end, targets[qid])) for qid, end, _ in results]
    report = dict(
        variant="direct",
        queries=rows,
        usage=accounting(earlier + fresh),
        original_usage=accounting(earlier),
        selected_usage=accounting(selected),
        new_usage=accounting(fresh),
        shared_usage=accounting([]),
        mean_f1=mean(row["pairs"]["f1"] for row in rows),
        failures=sum(row["status"] in ("failed", "limit") for row in rows),
        traces={f.name: sha(f) for f in out.glob("*.jsonl")},
    )
    write_new(out / "summary.json", report)
    return report
