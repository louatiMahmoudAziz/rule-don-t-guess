#!/usr/bin/env python3
"""Rescore every saved answer with the old (parentheses optional) and the corrected (parentheses
required) pair parser, and write results/RESCORING_AUDIT.md. Reads gold answers; changes nothing else."""
import json, re, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from oolong_pairs import data, scorer

OLD = re.compile(r"\(?\s*(\d+)\s*,\s*(\d+)\s*\)?")


def old_parse(text):
    return {(min(int(a), int(b)), max(int(a), int(b))) for a, b in OLD.findall(text) if a != b}


def main():
    rows, gold = [], {}
    included = set()
    rp = ROOT / "results" / "runs.jsonl"
    if rp.exists():
        included = {(r["system"], r["len"], r["qid"]) for r in map(json.loads, open(rp, encoding="utf-8"))}
    for folder, role in (("results/answers", "comparison"), ("results/discarded", "excluded"), ("results_diag/answers", "diagnostic")):
        for f in sorted((ROOT / folder).glob("*.txt")) if (ROOT / folder).exists() else []:
            system, n, q = f.stem.rsplit("_", 2)
            n, q = int(n), int(q[1:])
            if n not in gold:
                gold[n] = {int(it["id"]): scorer.parse_pairs(it["answer"]) for it in data.load_official_pairs(ROOT / "data", n)}
            g, text = gold[n][q], f.read_text(encoding="utf-8")
            o, s = old_parse(text), scorer.parse_pairs(text)
            rows.append((folder, role, system, n, q, len(o), len(s), scorer.prf(o, g)[2], scorer.prf(s, g)[2]))
    L = ["# Rescoring audit: parentheses now required in answer pairs", "",
         "| File | Role | Pairs (old parser) | Pairs (corrected) | F1 old | F1 corrected | Changed |", "|---|---|---|---|---|---|---|"]
    for folder, role, system, n, q, no, ns, fo, fs in rows:
        L.append(f"| {folder}/{system}_{n}_q{q}.txt | {role} | {no} | {ns} | {fo:.3f} | {fs:.3f} | {'yes' if (no != ns or fo != fs) else 'no'} |")
    changed_incl = [r for r in rows if r[1] == "comparison" and (r[5] != r[6] or r[7] != r[8])]
    L += ["", f"Included comparison answers whose score changed: {len(changed_incl)}."]
    (ROOT / "results" / "RESCORING_AUDIT.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
