#!/usr/bin/env python3
"""Gate 1 - benchmark fidelity. TEST CODE: reads gold labels.

For every available context length and all 20 queries, checks that the interpreter
applied to GOLD labels reproduces the official gold pair set exactly, under each of
the four date-semantics variants. Also prints each official question next to its
spec so the transcription can be checked by eye.

    python scripts/gate1_verify.py --data data
Exit code 0 only if one semantics variant reproduces every answer set.
"""
import argparse, itertools, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from oolong_pairs import data, records, queries, scorer


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", default="data"); ap.add_argument("--show-questions", action="store_true")
    ap.add_argument("--expect-lens", type=int, nargs="+", help="context lengths that MUST be present (default: every length that has an official answer file)")
    ap.add_argument("--allow-synthetic", action="store_true", help="smoke-test mode for the synthetic fixture; never counts as Gate 1")
    a = ap.parse_args(); d = Path(a.data)
    problems = []
    if not (d / "manifest.json").exists():
        print(f"GATE 1 FAILED: no manifest.json in {d} - run scripts/fetch_data.py first."); return 1
    man = data.verify_manifest(d)
    synthetic = bool(man.get("synthetic"))
    if synthetic and not a.allow_synthetic:
        print("GATE 1 FAILED: this is the synthetic fixture, not the official benchmark."); return 1
    have_ctx = set(data.available_lengths(d))
    have_ans = {int(p.stem.rsplit("-", 1)[1]) for p in (d / "pairs").glob("oolong-pairs-*.json")}
    expected = set(a.expect_lens) if a.expect_lens else have_ans
    if not expected:
        problems.append("no official answer files found: nothing to verify")
    for n in sorted(expected - have_ctx):
        problems.append(f"len={n}: context file missing")
    for n in sorted(expected - have_ans):
        problems.append(f"len={n}: official answer file missing")
    lens = sorted(expected & have_ctx & have_ans)
    variants = [queries.Semantics(s, v) for s, v in itertools.product((True, False), (True, False))]
    fails = {v: [] for v in variants}
    compared = 0
    for n in lens:
        ctx = data.load_context(d, n)
        unl = records.parse_context(ctx["text"])
        lab = records.parse_context(ctx["text_with_labels"], with_labels=True)
        records.check_alignment(unl, lab)
        users, dates, gold = [r.user for r in lab], [r.date for r in lab], [r.gold for r in lab]
        print(f"len={n}: {len(lab)} records, {len(set(users))} users")
        items = data.load_official_pairs(d, n)
        ids = sorted(int(it["id"]) for it in items)
        if ids != list(range(1, 21)):
            problems.append(f"len={n}: expected question ids 1..20 exactly once, found {ids}")
            continue
        for item in items:
            qid = int(item["id"]); q = queries.QUERIES[qid]
            if a.show_questions and n == lens[0]:
                print(f"\n[Q{qid}] {item['question']}\n   spec: {q}")
            official = scorer.parse_pairs(item["answer"])
            if len(official) != len(item["answer"]):
                problems.append(f"len={n} Q{qid}: official answer has duplicate, self- or unparseable pairs")
            compared += 1
            for v in variants:
                mine = queries.answer(q, users, dates, gold, v)
                if mine != official:
                    fails[v].append((n, qid, len(mine), len(official), len(mine ^ official)))
    for v in variants:
        print(f"{v}: {'no mismatches' if not fails[v] else f'{len(fails[v])} mismatches'} over {compared} comparisons")
        for f in fails[v][:10]:
            print("    len=%d Q%d mine=%d official=%d symdiff=%d" % f)
    for pr in problems:
        print("PROBLEM:", pr)
    ok = [v for v in variants if not fails[v]]
    complete = bool(lens) and compared == 20 * len(lens) and compared > 0 and not problems
    if ok and complete:
        tag = "SYNTHETIC SMOKE TEST PASSED (this is NOT Gate 1)" if synthetic else "GATE 1 PASSED"
        print(f"\n{tag}: {len(lens)} contexts x 20 queries = {compared} gold-answer sets reproduced with {ok[0]}."
              + ("" if synthetic else " Freeze this Semantics for all later runs."))
        return 0
    print(f"\nGATE 1 FAILED ({compared} comparisons, {len(problems)} structural problems): "
          "no end-to-end quality conclusions are permitted."); return 1


if __name__ == "__main__":
    sys.exit(main())
