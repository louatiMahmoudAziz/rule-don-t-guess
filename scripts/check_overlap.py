#!/usr/bin/env python3
"""Are the context windows of different lengths independent samples, or do they overlap?

    python scripts/check_overlap.py --data data

For every pair of lengths: share of the SHORTER context's records (same user, date, text) and
question texts that also occur in the longer one, user-ID overlap, and whether the shorter is a
prefix of the longer. Reads the unlabeled column only.

Reading the result
  record overlap ~0 and text overlap small : contexts are separate draws (they may still share the
                                             underlying TREC question pool - see text overlap).
  shorter is a prefix / near-total overlap : contexts are NESTED. They are not independent units;
                                             a paired test over lengths then has an effective n near 1.
"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from oolong_pairs import data, records


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", default="data"); a = ap.parse_args()
    d = Path(a.data); lens = data.available_lengths(d)
    ctx = {n: records.parse_context(data.load_context(d, n)["text"]) for n in lens}
    key = lambda r: (r.user, r.date, r.text)
    worst = 0.0
    print(f"{'short':>8} {'long':>8} {'rec_overlap':>11} {'text_overlap':>12} {'user_overlap':>12} {'prefix':>6}")
    for i, s in enumerate(lens):
        for l in lens[i + 1:]:
            S, Lg = ctx[s], ctx[l]
            rec = len({key(r) for r in S} & {key(r) for r in Lg}) / len({key(r) for r in S})
            txt = len({r.text for r in S} & {r.text for r in Lg}) / len({r.text for r in S})
            usr = len({r.user for r in S} & {r.user for r in Lg}) / len({r.user for r in S})
            prefix = [key(r) for r in S] == [key(r) for r in Lg[:len(S)]]
            worst = max(worst, rec)
            print(f"{s:>8} {l:>8} {rec:>11.3f} {txt:>12.3f} {usr:>12.3f} {str(prefix):>6}")
    for n in lens:
        t = [r.text for r in ctx[n]]
        print(f"len={n}: {len(t)} records, {len(set(t))} distinct question texts, {len({r.user for r in ctx[n]})} users")
    print("\nVERDICT:", "contexts share records - do NOT treat lengths as independent units." if worst > 0.05
          else "no material record overlap; check text_overlap for shared question-pool dependence.")


if __name__ == "__main__":
    main()
