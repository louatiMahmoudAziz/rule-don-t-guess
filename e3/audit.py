"""Rebuild E3 accounting from raw requests and responses, including an interrupted last call."""

import argparse
import json
from pathlib import Path

from inference_cost import CostModel, PRICING_VERSION
from .calls import accounting


def read_attempts(path):
    pending = None
    count = 0
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            event = json.loads(line)
            if event["event"] == "request":
                if pending or event["call_id"] != count + 1:
                    raise ValueError("Duplicate or missing request")
                pending = event
                count += 1
            elif event["event"] == "response":
                if not pending or any(
                    pending[k] != event[k] for k in ("call_id", "role", "turn", "parent")
                ):
                    raise ValueError("Unmatched response")
                try:
                    raw = json.loads(event.get("body", ""))
                except (ValueError, RecursionError):
                    raw = None
                usage = raw.get("usage") if isinstance(raw, dict) else None
                if not isinstance(usage, dict):
                    usage = {}
                rates = CostModel.resolve(pending["body"]["model"])
                charge = rates.account(
                    input_tokens=usage.get("prompt_tokens"),
                    output_tokens=usage.get("completion_tokens"),
                    latency_seconds=event["charge"]["latency_seconds"],
                )
                if charge != event["charge"]:
                    raise ValueError("Charge disagrees with raw usage or tariff")
                yield dict(role=pending["role"], interrupted=False, **charge)
                pending = None
    if pending:
        rates = CostModel.resolve(pending["body"]["model"])
        yield dict(
            role=pending["role"],
            interrupted=True,
            **rates.account(input_tokens=None, output_tokens=None, latency_seconds=None),
        )


def audit(root):
    protocol = json.loads((root / "protocol.json").read_bytes())
    if protocol["experiment"] != "E3" or protocol["price_version"] != PRICING_VERSION:
        raise ValueError("Incompatible protocol")
    all_calls = []
    incomplete = []
    for qid in protocol["queries"]:
        path = root / f"q{qid:02d}.jsonl"
        if not path.is_file():
            incomplete.append(qid)
            continue
        calls = list(read_attempts(path))
        with path.open(encoding="utf-8") as file:
            if not any(json.loads(line)["event"] == "query_end" for line in file):
                incomplete.append(qid)
        all_calls.extend(calls)
    return dict(
        incomplete_queries=incomplete,
        interrupted_requests=sum(c["interrupted"] for c in all_calls),
        usage=accounting(all_calls),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    print(json.dumps(audit(parser.parse_args().run), indent=2))
