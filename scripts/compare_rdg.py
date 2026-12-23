"""Controlled comparison on the same cached observations. Scoring happens after execution."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path

from oolong_pairs import data, records, queries, scorer
from rdg.backends import Cached, Chat, ModelGenerator, add_chat_flags
from rdg.contracts import Contract
from rdg.engine import Session
from rdg.graph import Graph
from rdg.routes import Rules
from rdg.tasks import extract, interpret


def evaluate(spec, output, reference_rows):
    labels = [r.gold for r in reference_rows]
    if spec.startswith("pairs:"):
        q = queries.QUERIES[int(spec.split(":")[1])]
        expected = queries.answer(
            q, [r.user for r in reference_rows], [r.date for r in reference_rows], labels
        )
        return "pair_f1", scorer.prf(scorer.parse_pairs(output), expected)[2]
    if spec == "mode":
        return "exact", int(output == max(records.LABELS, key=labels.count))
    if spec.startswith("count:"):
        return "absolute_error", abs(int(output) - labels.count(spec.split(":")[1]))
    raise ValueError(f"Unsupported metric for {spec}")


def compare(root, window, tasks, contract, seeds, planner=None, policies=None):
    data.verify_manifest(root / "data")
    ctx = data.load_context(root / "data", window)
    items = extract(ctx["text"])
    cache = Cached.from_files(root / "labels", window, len(items), records.LABELS)
    compiled = [interpret(spec) for spec in tasks]
    rows = records.parse_context(ctx["text_with_labels"], with_labels=True)
    records.check_alignment(records.parse_context(ctx["text"]), rows)
    if policies is None:
        policies = ["adaptive", "static", "random"] + (["model"] if planner else [])
    if "model" in policies and planner is None:
        raise ValueError("The model generator requires a planner")
    for seed in seeds:
        for task in compiled:
            for policy in policies:
                generator = ModelGenerator(planner) if policy == "model" else Rules(policy)
                session = Session(Graph(task, items), replace(contract, seed=seed), cache, generator)
                result = session.run()
                metric, score = (
                    (None, None) if result.output is None else evaluate(task.name, result.output, rows)
                )
                yield dict(
                    policy=policy,
                    seed=seed,
                    task=task.name,
                    status=result.status,
                    reason=result.reason,
                    metric=metric,
                    score=score,
                    verifications=result.verifications,
                    residual=result.residual,
                    capped_groups=result.capped_groups,
                    planning_cost=asdict(session.planning_cost),
                    planning_seconds=sum(e.planning_seconds for e in session.events),
                    elapsed=result.elapsed,
                    picks=[
                        i
                        for e in session.events
                        if e.receipt and e.operation == "Verify"
                        for i in e.chosen.ids
                    ],
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--window", type=int, default=8192)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", default=["pairs:11", "count:HUM", "mode"])
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument(
        "--policies",
        nargs="+",
        choices=["adaptive", "static", "random", "confidence", "model"],
        help="Route generators to compare. Defaults to adaptive, static and random.",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--planner", help="Optional live model name for the fourth generator")
    parser.add_argument("--endpoint")
    parser.add_argument("--token-bound", type=int)
    parser.add_argument("--max-output", type=int, default=1024)
    parser.add_argument("--micros-per-token", type=int, default=0)
    add_chat_flags(parser)
    a = parser.parse_args()
    c = Contract(**json.loads(a.contract.read_text(encoding="utf-8")))
    planner = None
    if a.planner:
        if not a.endpoint or not a.token_bound:
            parser.error("Choose --endpoint and --token-bound for model planning")
        if c.max_micros is not None and a.micros_per_token <= 0:
            parser.error("Set a reference --micros-per-token for a monetary budget")
        planner = Chat(
            a.endpoint,
            a.planner,
            a.token_bound,
            a.max_output,
            a.micros_per_token,
            disable_thinking=a.disable_thinking,
            log_raw_responses=a.log_raw_responses,
        )
    a.out.parent.mkdir(exist_ok=True, parents=True)
    config = dict(
        window=a.window,
        contract=asdict(c),
        planner=a.planner,
        token_bound=a.token_bound,
        max_output=a.max_output,
        micros_per_token=a.micros_per_token,
    )
    if a.disable_thinking and planner:
        config["disable_thinking"] = True
    with a.out.open("x", encoding="utf-8") as stream:
        for row in compare(a.root, a.window, a.tasks, c, a.seeds or [c.seed], planner, a.policies):
            stream.write(json.dumps(dict(config=config, **row)) + "\n")
            stream.flush()
            print(
                row["task"],
                row["policy"],
                row["seed"],
                row["status"],
                row["metric"],
                row["score"],
                row["verifications"],
            )


if __name__ == "__main__":
    main()
