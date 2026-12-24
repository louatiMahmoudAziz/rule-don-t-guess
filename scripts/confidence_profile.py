"""Reported confidence distributions, by source and stage. A near-degenerate
signal makes both the fix-break AUROC and any acceptance gate uninformative."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def from_label_file(path):
    rows = []
    with path.open(encoding="utf8") as stream:
        for line in stream:
            r = json.loads(line)
            rows.append((path.stem, r["label"], float(r["confidence"])))
    return rows


def from_run(root):
    """Verification confidences survive in the journals even though the runner
    replaces them with a constant before the state update."""
    rows = []
    for path in sorted(root.rglob("*.jsonl")):
        with path.open(encoding="utf8") as stream:
            for line in stream:
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if event.get("event") != "labels":
                    continue
                stage = str(event.get("stage", "unknown"))
                for row in event.get("rows", ()):
                    if "confidence" in row:
                        rows.append((stage, row["label"], float(row["confidence"])))
    return rows


def report(name, rows):
    if not rows:
        print(f"\n{name}: no confidences found")
        return
    stages = sorted({s for s, _, _ in rows})
    print(f"\n{name}: {len(rows)} labelled records across stages {stages}")
    for stage in stages:
        values = [c for s, _, c in rows if s == stage]
        counts = Counter(round(v, 4) for v in values)
        distinct = len(counts)
        top = counts.most_common(8)
        share = max(counts.values()) / len(values)
        print(f"  stage {stage:<10} n={len(values):<7} distinct={distinct:<5} "
              f"min={min(values):.3f} max={max(values):.3f} modal_share={share:.3f}")
        print("    " + "  ".join(f"{v}:{n}" for v, n in top))
        if distinct <= 3 or share >= 0.9:
            print("    WARNING: near-degenerate. Thresholding this signal cannot separate "
                  "fixes from breaks; collect token logprobs instead.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, nargs="*", default=[], help="labels/*.jsonl cache files")
    parser.add_argument("--runs", type=Path, nargs="*", default=[], help="experiment run directories")
    args = parser.parse_args()
    if not args.labels and not args.runs:
        parser.error("Supply --labels and/or --runs")
    for path in args.labels:
        if not path.is_file():
            print(f"\n{path}: missing")
            continue
        report(path.as_posix(), from_label_file(path))
    for root in args.runs:
        if not root.is_dir():
            print(f"\n{root}: missing")
            continue
        report(root.as_posix(), from_run(root))


if __name__ == "__main__":
    main()
