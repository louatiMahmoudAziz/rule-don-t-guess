#!/usr/bin/env python3
"""Build a SYNTHETIC fixture in the assumed official layout, for smoke tests only.
Results on this fixture are not benchmark results and say nothing about real headroom.
Gold answers are produced by the independent brute-force reference in tests/reference.py.
"""
import argparse, hashlib, json, random, sys
from datetime import date, timedelta
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from oolong_pairs.records import LABELS, LABEL_NAMES
from tests.reference import brute_force_pairs


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="synthetic_data")
    ap.add_argument("--sizes", type=int, nargs="+", default=[200, 400, 800, 1600, 3200, 6400])
    a = ap.parse_args(); out = Path(a.out)
    (out / "pairs").mkdir(parents=True, exist_ok=True); (out / "contexts").mkdir(exist_ok=True)
    files = {}
    for k, n in enumerate(a.sizes):
        rng = random.Random(n)
        n_users = max(8, n // 6)
        ids = rng.sample(range(10000, 99999), n_users)
        weights = [1 / (i + 1) ** 0.7 for i in range(n_users)]          # skewed activity
        rows = []
        for _ in range(n):
            u = rng.choices(ids, weights)[0]
            d = date(2022, 10, 1) + timedelta(days=rng.randrange(300))
            lab = rng.choices(LABELS, [22, 23, 22, 16, 15, 2])[0]        # roughly TREC-like, ABBR rare
            rows.append((d, u, f"synthetic question {rng.randrange(10**6)} ?", lab))
        fmt = lambda r, with_label: (f"Date: {r[0].strftime('%b %d, %Y')} || User: {r[1]} || Instance: {r[2]}"
                                     + (f" || Label: {LABEL_NAMES[r[3]]}" if with_label else ""))
        clen = 1024 * 2 ** k
        ctx = {"context_len": clen, "context_window_id": k, "synthetic": True,
               "text": "The following lines contain questions.\n" + "\n".join(fmt(r, False) for r in rows),
               "text_with_labels": "The following lines contain questions.\n" + "\n".join(fmt(r, True) for r in rows)}
        (out / "contexts" / f"trec_coarse_{clen}.json").write_text(json.dumps(ctx))
        qs = [{"id": str(q), "question": f"(synthetic stand-in for official question {q})",
               "answer": [f"({x}, {y})" for x, y in sorted(brute_force_pairs(q, rows))], "type": "list_of_answers"}
              for q in range(1, 21)]
        (out / "pairs" / f"oolong-pairs-{clen}.json").write_text(json.dumps(qs))
    for p in sorted(out.rglob("*.json")):
        if p.name != "manifest.json":
            files[str(p.relative_to(out))] = {"sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "bytes": p.stat().st_size}
    (out / "manifest.json").write_text(json.dumps({"synthetic": True, "files": files}, indent=1))
    print("wrote synthetic fixture to", out)


if __name__ == "__main__":
    main()
