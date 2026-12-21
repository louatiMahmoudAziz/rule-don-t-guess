"""Run a self-contained demo, a cached window, or an explicitly configured chat server."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from datetime import date
from pathlib import Path

from oolong_pairs import data, records

from .backends import Cached, Chat, ModelBackend, ModelGenerator, add_chat_flags
from .contracts import Contract
from .engine import Session
from .graph import Graph, Item, Observation
from .routes import Rules
from .tasks import extract, interpret


def demo():
    # Query 11 requires a partner with exactly one entity. Two changes are jointly necessary.
    rows = [
        ("Where is Paris?", 1),
        ("Who wrote Hamlet?", 1),
        ("Name a mineral.", 1),
        ("Name an animal.", 2),
        ("What does CPU stand for?", 2),
        ("Name a plant.", 2),
    ]
    items = tuple(Item(text, key, date(2023, 1, 1)) for text, key in rows)
    labels = ["ENTY", "ENTY", "ENTY", "ENTY", "ABBR", "ENTY"]
    corrected = ["LOC", "HUM", "ENTY", "ENTY", "ABBR", "ENTY"]
    initial = [Observation(v, 0.6, source="demo") for v in labels]
    verification = [Observation(v, 0.9, source="demo") for v in corrected]
    return items, Cached(initial, verification)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--cache", type=Path, help="Pilot directory containing data/ and labels/")
    source.add_argument(
        "--input", type=Path, help="JSON list of {text, key, when} for live classification"
    )
    parser.add_argument("--window", type=int, default=8192)
    parser.add_argument("--task", default="pairs:11", help="pairs:QID, count:LABEL, mode, join:LABEL")
    parser.add_argument(
        "--table", type=Path, help="JSON object from integer user ids to weights for join"
    )
    parser.add_argument(
        "--policy", choices=["adaptive", "static", "random", "confidence", "model"], default="adaptive"
    )
    parser.add_argument("--contract", type=Path, help="JSON object with Contract fields")
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--endpoint", help="Full chat completions URL, required for live calls")
    parser.add_argument("--classifier")
    parser.add_argument("--verifier")
    parser.add_argument("--planner")
    parser.add_argument("--token-bound", type=int, help="Server maximum total tokens per request")
    parser.add_argument("--max-output", type=int, default=1024)
    parser.add_argument("--micros-per-token", type=int, default=0)
    add_chat_flags(parser)
    args = parser.parse_args()

    def read(path):
        return json.loads(path.read_text(encoding="utf-8"))

    def chat(name):
        if not args.endpoint or not name or not args.token_bound:
            parser.error("Supply the endpoint, model name and --token-bound for every live model")
        if contract.max_micros is not None and args.micros_per_token <= 0:
            parser.error("Set a reference --micros-per-token for a monetary budget")
        return Chat(
            args.endpoint,
            name,
            args.token_bound,
            args.max_output,
            args.micros_per_token,
            disable_thinking=args.disable_thinking,
            log_raw_responses=args.log_raw_responses,
        )

    try:
        if args.trace:
            if args.trace.exists():
                parser.error("Choose a new trace path to avoid overwriting an earlier run")
            args.trace.parent.mkdir(exist_ok=True, parents=True)
        weights = {int(k): v for k, v in read(args.table).items()} if args.table else None
        task = interpret(args.task, table=weights)
        if (args.input or args.policy == "model") and not args.contract:
            parser.error("Live calls require an explicit --contract")
        contract = (
            Contract(**read(args.contract))
            if args.contract
            else Contract(3, batch=3, level="I1" if args.cache else "I2")
        )
        if args.cache:
            ctx = data.load_context(args.cache / "data", args.window)
            items = extract(ctx["text"])
            backend = Cached.from_files(args.cache / "labels", args.window, len(items), task.labels)
        elif args.input:
            rows = read(args.input)
            if not isinstance(rows, list) or any(set(r) - {"text", "key", "when"} for r in rows):
                parser.error("Input rows must contain only text, key and optional when")
            items = tuple(
                Item(r["text"], r["key"], date.fromisoformat(r["when"]) if r.get("when") else None)
                for r in rows
            )
            if args.task.startswith("pairs:") and any(i.when is None for i in items):
                parser.error("Pair queries require an ISO date in when")
            backend = ModelBackend(
                chat(args.classifier),
                chat(args.verifier),
                task.labels,
                "Classify each question by its expected answer type. " + json.dumps(records.LABEL_NAMES),
            )
        else:
            items, backend = demo()
        generator = ModelGenerator(chat(args.planner)) if args.policy == "model" else Rules(args.policy)
        session = Session(Graph(task, items), contract, backend, generator)
        result = session.run()
        summary = {
            "task": task.name,
            "items": len(items),
            "policy": args.policy,
            "contract": asdict(contract),
            "source": "cache" if args.cache else "live" if args.input else "demo",
            "planning_cost": asdict(session.planning_cost),
            "result": asdict(result),
        }
        if args.disable_thinking and (args.input or args.policy == "model"):
            summary["disable_thinking"] = True
        if args.trace:
            with args.trace.open("x", encoding="utf-8") as stream:
                json.dump(dict(summary, events=[asdict(e) for e in session.events]), stream, indent=2)
        print(json.dumps(summary, indent=2))
        return 0 if result.status == "complete" else 2
    except (ValueError, TypeError, KeyError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
