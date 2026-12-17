#!/usr/bin/env python3
"""Scorer-equivalence check, offline. No official OOLONG-Pairs scorer is public (see
results_offline/SCORER_EQUIVALENCE.md), so this measures how much the scores of the SAVED pilot
answers depend on the parsing/scoring choices an official scorer could plausibly make.

    python scripts/scorer_sensitivity.py --answers <results>/answers --data data

Variants (all compute pair-set F1 against the official answer list unless stated):
  ours        parentheses required; unordered; duplicates and self-pairs dropped   (the reported scorer)
  ordered     a predicted "(b, a)" with b > a is a different pair, hence a false positive
              (the question text asks for "lower ID first")
  multiset    every parsed item counts in precision's denominator (duplicates are false positives)
  selfpairs   "(a, a)" items count as false positives
  optparen    the pre-25-November pattern with optional parentheses (known to read dates as pairs)
  strictlist  only lines consisting solely of "(a, b)" (optionally bulleted/quoted/comma-ended) count
  exact       1 if the canonical pair set equals gold exactly, else 0 (not F1)
"""
import argparse, json, re, sys
from pathlib import Path
from statistics import mean
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from oolong_pairs import scorer, data

PAIR = re.compile(r"\(\s*(\d+)\s*,\s*(\d+)\s*\)")
OPT = re.compile(r"\(?\s*(\d+)\s*,\s*(\d+)\s*\)?")
LINE = re.compile(r"^\s*(?:[-*]\s*)?['\"]?\(\s*(\d+)\s*,\s*(\d+)\s*\)['\"]?\s*,?\s*$")


def f1(tp, npred, ngold):
    if npred == 0 and ngold == 0:
        return 1.0
    return 2 * tp / (npred + ngold) if npred + ngold else 0.0


def variants(text, gold):
    raw = [(int(a), int(b)) for a, b in PAIR.findall(text)]
    canon = scorer.parse_pairs(text)
    out = {"ours": scorer.prf(canon, gold)[2]}
    ordered = {p for p in raw if p[0] != p[1]}
    out["ordered"] = f1(len(ordered & gold), len(ordered), len(gold))
    items = [tuple(sorted(p)) for p in raw if p[0] != p[1]]
    out["multiset"] = f1(len(set(items) & gold), len(items), len(gold))
    selfs = sum(p[0] == p[1] for p in raw)
    out["selfpairs"] = f1(len(canon & gold), len(canon) + selfs, len(gold))
    opt = {tuple(sorted((int(a), int(b)))) for a, b in OPT.findall(text) if a != b}
    out["optparen"] = f1(len(opt & gold), len(opt), len(gold))
    strict = set()
    for line in text.splitlines():
        mm = LINE.match(line)
        if mm and mm.group(1) != mm.group(2):
            strict.add(tuple(sorted((int(mm.group(1)), int(mm.group(2))))))
    out["strictlist"] = f1(len(strict & gold), len(strict), len(gold))
    out["exact"] = float(canon == gold)
    diag = {"items": len(raw), "reversed": sum(p[0] > p[1] for p in raw), "dupes": len(items) - len(set(items)),
            "self": selfs, "pred_pairs": len(canon), "gold_pairs": len(gold)}
    return out, diag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", required=True); ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results_offline/scorer_sensitivity.json")
    a = ap.parse_args()
    gold_cache, rows = {}, []
    for f in sorted(Path(a.answers).glob("*.txt")):
        m = re.match(r"(.+)_(\d+)_q(\d+)\.txt$", f.name)
        system, n, qid = m.group(1), int(m.group(2)), int(m.group(3))
        if n not in gold_cache:
            gold_cache[n] = {int(x["id"]): scorer.parse_pairs(x["answer"] if isinstance(x["answer"], str) else "\n".join(x["answer"]))
                             for x in data.load_official_pairs(Path(a.data), n)}
        v, dg = variants(f.read_text(), gold_cache[n][qid])
        rows.append({"system": system, "len": n, "qid": qid, "scores": v, "diag": dg})
    names = list(rows[0]["scores"])
    print(f"{'system':<16}{'len':>6}{'q':>4} " + " ".join(f"{k:>10}" for k in names) + "   items rev dup self")
    for r in rows:
        print(f"{r['system']:<16}{r['len']:>6}{r['qid']:>4} " + " ".join(f"{r['scores'][k]:10.4f}" for k in names)
              + f"   {r['diag']['items']:5d} {r['diag']['reversed']:3d} {r['diag']['dupes']:3d} {r['diag']['self']:4d}")
    print("\nmax |variant - ours| over all saved answers:")
    for k in names[1:]:
        if k == "exact":
            continue
        d = [abs(r["scores"][k] - r["scores"]["ours"]) for r in rows]
        print(f"  {k:<11} {max(d):.4f}  (answers affected: {sum(x > 1e-12 for x in d)} of {len(d)})")
    # does any variant change the ranking of systems on a (len, query)?
    flips = []
    groups = {}
    for r in rows:
        groups.setdefault((r["len"], r["qid"]), []).append(r)
    for key, g in groups.items():
        base = sorted(g, key=lambda r: -r["scores"]["ours"])
        for k in names[1:]:
            if k == "exact":
                continue
            alt = sorted(g, key=lambda r: -r["scores"][k])
            bo = [(r["system"], round(r["scores"]["ours"], 6)) for r in base]
            # compare strict pairwise orderings only
            for i in range(len(g)):
                for j in range(len(g)):
                    si, sj = g[i]["scores"], g[j]["scores"]
                    if si["ours"] > sj["ours"] + 1e-12 and si[k] < sj[k] - 1e-12:
                        flips.append((key, k, g[i]["system"], g[j]["system"]))
    print(f"\nstrict pairwise ranking reversals between systems on the same (len, query): {len(flips)}")
    for fl in flips:
        print("  ", fl)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"rows": rows, "ranking_reversals": flips}, indent=1))
    # Gate-1 style check: official answer lists parse to themselves under every variant that applies to them
    bad = 0
    for n, gq in gold_cache.items():
        for x in data.load_official_pairs(Path(a.data), n):
            txt = x["answer"] if isinstance(x["answer"], str) else "\n".join(x["answer"])
            v, dg = variants(txt, gq[int(x["id"])])
            bad += dg["reversed"] + dg["dupes"] + dg["self"]
    print(f"official answer lists for contexts {sorted(gold_cache)}: reversed/duplicate/self items = {bad}")


if __name__ == "__main__":
    main()
