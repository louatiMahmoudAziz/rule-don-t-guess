"""Does a verifier's reported confidence separate the labels it fixes from the
labels it breaks? Blocking a share b of breaks while wrongly blocking a share f
of fixes beats unconditional overwrite only when b/f exceeds fixes/breaks."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from oolong_pairs import data, records


def auroc(positive, negative):
    """Mann-Whitney statistic with averaged ranks. None when either side is empty."""
    if not positive or not negative:
        return None
    merged = sorted([(v, 1) for v in positive] + [(v, 0) for v in negative])
    ranks, i = [0.0] * len(merged), 0
    while i < len(merged):
        j = i
        while j + 1 < len(merged) and merged[j + 1][0] == merged[i][0]:
            j += 1
        shared = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[k] = shared
        i = j + 1
    total = sum(r for r, (_, label) in zip(ranks, merged) if label)
    n = len(positive)
    return (total - n * (n + 1) / 2) / (n * len(negative))


def gold(root, window):
    ctx = data.load_context(root / "data", window)
    rows = records.parse_context(ctx["text_with_labels"], with_labels=True, min_parse_rate=1.0)
    records.check_alignment(records.parse_context(ctx["text"], min_parse_rate=1.0), rows)
    return [r.gold for r in rows]


def label_file(path):
    out = {}
    with path.open(encoding="utf8") as stream:
        for line in stream:
            r = json.loads(line)
            out[int(r["idx"])] = (r["label"], float(r["confidence"]))
    return out


def verification_events(root):
    """Replay the journals in order: the last cheap label before a verify event is
    the state that verification overwrote."""
    out = []
    for path in sorted(root.rglob("*.jsonl")):
        prior = {}
        with path.open(encoding="utf8") as stream:
            for line in stream:
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if event.get("event") != "labels":
                    continue
                verify = str(event.get("stage", "")) == "verify"
                for row in event.get("rows", ()):
                    i = int(row["idx"])
                    if not verify:
                        prior[i] = (row["label"], float(row["confidence"]))
                    elif i in prior:
                        out.append((i, prior[i], (row["label"], float(row["confidence"])), path))
    return out


def classify(truth, weak, strong):
    """fix: only the verifier is right. break: only the weak pass was right."""
    pairs = []
    for i, (wl, wc) in weak.items():
        if i not in strong:
            continue
        sl, sc = strong[i]
        if wl == sl:
            continue
        g = truth[i]
        if sl == g:
            pairs.append(("fix", wc, sc, sc - wc))
        elif wl == g:
            pairs.append(("break", wc, sc, sc - wc))
        else:
            pairs.append(("neither", wc, sc, sc - wc))
    return pairs


def sweep(pairs):
    """Net records gained against unconditional overwrite at each margin threshold."""
    fixes = [p for p in pairs if p[0] == "fix"]
    breaks = [p for p in pairs if p[0] == "break"]
    if not fixes or not breaks:
        return
    need = len(fixes) / len(breaks)
    print(f"  fixes={len(fixes)} breaks={len(breaks)} neither={len(pairs) - len(fixes) - len(breaks)}")
    print(f"  unconditional overwrite nets {len(fixes) - len(breaks):+d} records")
    print(f"  a perfect gate nets {len(fixes):+d} records; break-even needs b/f > {need:.3f}")
    for signal, index in (("verifier confidence", 2), ("confidence margin", 3)):
        pos = [p[index] for p in fixes]
        neg = [p[index] for p in breaks]
        score = auroc(pos, neg)
        print(f"\n  {signal}: AUROC(fix vs break) = {'n/a' if score is None else f'{score:.3f}'}")
        if score is not None and score < 0.55:
            print("    Near chance. No threshold on this signal can beat unconditional overwrite.")
        print(f"    {'threshold':>10} {'b (breaks blocked)':>20} {'f (fixes blocked)':>19} "
              f"{'b/f':>7} {'net vs overwrite':>18}")
        values = sorted({p[index] for p in pairs})
        for t in values[:: max(1, len(values) // 12)]:
            # Accept the overwrite only when the signal clears the threshold.
            blocked_f = sum(p[index] < t for p in fixes)
            blocked_b = sum(p[index] < t for p in breaks)
            b, f = blocked_b / len(breaks), blocked_f / len(fixes)
            ratio = f"{b / f:.2f}" if f else "inf"
            print(f"    {t:>10.3f} {b:>20.3f} {f:>19.3f} {ratio:>7} {blocked_b - blocked_f:>+18d}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="folder holding data/ and labels/")
    parser.add_argument("--window", type=int, default=16384)
    parser.add_argument("--pair", type=Path, nargs=2, metavar=("WEAK", "STRONG"),
                        help="two label caches to compare as an unbiased full-pass cross-check")
    parser.add_argument("--runs", type=Path, nargs="*", default=[],
                        help="experiment directories whose journals hold real verification events")
    args = parser.parse_args()
    if not args.pair and not args.runs:
        parser.error("Supply --pair and/or --runs")
    truth = gold(args.root, args.window)

    if args.pair:
        weak, strong = (label_file(p) for p in args.pair)
        print(f"\nFULL-PASS CROSS-CHECK  {args.pair[0].name} -> {args.pair[1].name}")
        sweep(classify(truth, weak, strong))

    for root in args.runs:
        found = verification_events(root)
        print(f"\nLIVE VERIFICATION EVENTS  {root.as_posix()}  ({len(found)} rechecked records)")
        if not found:
            print("  No paired verify events. Check that the run journals include stage=verify labels.")
            continue
        weak = {i: w for i, w, _, _ in found}
        strong = {i: s for i, _, s, _ in found}
        sweep(classify(truth, weak, strong))


if __name__ == "__main__":
    main()
