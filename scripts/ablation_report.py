"""Compact summary of the offline allocation ablation. Prints a pasteable report."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

# Direction of improvement for each metric emitted by compare_rdg.py.
HIGHER_BETTER = {"pair_f1": True, "exact": True, "absolute_error": False}
BASELINES = ("random", "confidence", "static")


def load(root):
    rows = []
    for path in sorted(root.glob("*.jsonl")):
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                r = json.loads(line)
                c = r["config"]["contract"]
                rows.append(
                    dict(
                        task=r["task"],
                        level=c["level"],
                        budget=c["verifications"],
                        fallback=bool(c["fallback"]),
                        policy=r["policy"],
                        seed=r["seed"],
                        metric=r["metric"],
                        score=r["score"],
                        used=r["verifications"],
                        status=r["status"],
                    )
                )
    return rows


def gain(metric, adaptive, other):
    """Positive means adaptive did better, whichever direction the metric runs."""
    if adaptive is None or other is None:
        return None
    return adaptive - other if HIGHER_BETTER[metric] else other - adaptive


def paired(rows):
    """One paired record per cell and seed, keyed by the baseline compared against."""
    cells = defaultdict(dict)
    for r in rows:
        cells[(r["task"], r["level"], r["budget"], r["fallback"], r["seed"])][r["policy"]] = r
    out = []
    for key, by_policy in sorted(cells.items()):
        a = by_policy.get("adaptive")
        if a is None:
            continue
        task, level, budget, fallback, seed = key
        for name in BASELINES:
            b = by_policy.get(name)
            if b is None:
                continue
            out.append(
                dict(
                    task=task,
                    level=level,
                    budget=budget,
                    fallback=fallback,
                    seed=seed,
                    metric=a["metric"],
                    baseline=name,
                    delta=gain(a["metric"], a["score"], b["score"]),
                    used_adaptive=a["used"],
                    used_baseline=b["used"],
                )
            )
    return out


def block(title, pairs, keyfunc):
    groups = defaultdict(list)
    for p in pairs:
        if p["delta"] is not None:
            groups[(keyfunc(p), p["baseline"])].append(p["delta"])
    if not groups:
        return
    print(f"\n{title}")
    print(f"  {'group':<22} {'baseline':<12} {'n':>5} {'mean delta':>12} {'sd':>9} {'nonzero':>8}")
    for (g, name), values in sorted(groups.items(), key=lambda kv: (str(kv[0][0]), kv[0][1])):
        sd = stdev(values) if len(values) > 1 else 0.0
        nonzero = sum(abs(v) > 1e-12 for v in values)
        print(f"  {str(g):<22} {name:<12} {len(values):>5} {mean(values):>12.4f} {sd:>9.4f} {nonzero:>8}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()

    rows = load(args.root)
    if not rows:
        parser.error(f"No .jsonl results under {args.root}")
    pairs = paired(rows)

    missing = [r for r in rows if r["score"] is None]
    incomplete = [r for r in rows if r["status"] != "complete"]
    print("COVERAGE")
    print(f"  runs            {len(rows)}")
    print(f"  policies        {sorted({r['policy'] for r in rows})}")
    print(f"  tasks           {sorted({r['task'] for r in rows})}")
    print(f"  levels          {sorted({r['level'] for r in rows})}")
    print(f"  budgets         {sorted({r['budget'] for r in rows})}")
    print(f"  seeds           {len(({r['seed'] for r in rows}))}")
    print(f"  no score        {len(missing)}")
    print(f"  not complete    {len(incomplete)}")

    # The headline question: does impact-aware ordering change the answer at all?
    block("POOLED (positive favours adaptive)", pairs, lambda p: "all")
    block("BY LEVEL", pairs, lambda p: p["level"])
    block("BY BUDGET", pairs, lambda p: f"v={p['budget']}")
    block("BY FALLBACK", pairs, lambda p: f"fallback={p['fallback']}")
    block("BY TASK", pairs, lambda p: p["task"])

    # The cost question: equal quality reached with fewer verifications still wins.
    print("\nVERIFICATIONS USED (fallback=false only)")
    used = defaultdict(list)
    for p in pairs:
        if not p["fallback"]:
            used[(p["budget"], p["baseline"])].append(p["used_adaptive"] - p["used_baseline"])
    print(f"  {'budget':<22} {'baseline':<12} {'n':>5} {'mean extra calls':>18}")
    for (budget, name), values in sorted(used.items()):
        print(f"  {'v=' + str(budget):<22} {name:<12} {len(values):>5} {mean(values):>18.2f}")

    if args.csv:
        with args.csv.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(pairs[0]))
            writer.writeheader()
            writer.writerows(pairs)
        print(f"\nPaired rows written to {args.csv}")


if __name__ == "__main__":
    main()
