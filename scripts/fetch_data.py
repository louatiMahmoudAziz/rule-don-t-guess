#!/usr/bin/env python3
"""Download and pin the official data. Run on a machine that can reach huggingface.co:

    pip install huggingface_hub datasets
    python scripts/fetch_data.py --out data --max-len 131072

Writes data/pairs/, data/contexts/ and data/manifest.json (sha256 + dataset revisions).
"""
import argparse, hashlib, json, shutil
from pathlib import Path

LENS = [2 ** k for k in range(10, 21)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--max-len", type=int, default=131072)
    ap.add_argument("--split", default="validation",
                    help="oolong-synth split holding the OOLONG-Pairs contexts (dataset card says validation)")
    a = ap.parse_args()
    from huggingface_hub import HfApi, hf_hub_download
    from datasets import load_dataset

    out = Path(a.out); (out / "pairs").mkdir(parents=True, exist_ok=True); (out / "contexts").mkdir(exist_ok=True)
    api = HfApi()
    rev_pairs = api.dataset_info("mit-oasys/oolong-pairs").sha
    rev_synth = api.dataset_info("oolongbench/oolong-synth").sha
    lens = [n for n in LENS if n <= a.max_len]
    for name in ["questions.json"] + [f"data/oolong-pairs-{n}.json" for n in lens]:
        src = hf_hub_download("mit-oasys/oolong-pairs", name, repo_type="dataset", revision=rev_pairs)
        shutil.copy(src, out / "pairs" / Path(name).name)

    ds = load_dataset("oolongbench/oolong-synth", split=a.split, revision=rev_synth, streaming=True)
    seen = {}
    for row in ds:
        if row["dataset"] != "trec_coarse" or row["context_len"] not in lens:
            continue
        key = (row["context_len"], row["context_window_id"])
        if key in seen:
            assert seen[key] == hashlib.sha256(row["context_window_text"].encode()).hexdigest()
            continue
        seen[key] = hashlib.sha256(row["context_window_text"].encode()).hexdigest()
        n_same_len = sum(1 for k in seen if k[0] == row["context_len"])
        # the pairs card says one context window per length; extra windows are kept with a suffix
        stem = f"trec_coarse_{row['context_len']}" if n_same_len == 1 else f"extra_w{row['context_window_id']}_trec_coarse_{row['context_len']}"
        (out / "contexts" / f"{stem}.json").write_text(json.dumps({
            "context_len": row["context_len"], "context_window_id": row["context_window_id"],
            "text": row["context_window_text"], "text_with_labels": row["context_window_text_with_labels"]}))
    files = {}
    for p in sorted(out.rglob("*.json")):
        if p.name != "manifest.json":
            files[str(p.relative_to(out))] = {"sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "bytes": p.stat().st_size}
    (out / "manifest.json").write_text(json.dumps({
        "mit-oasys/oolong-pairs": rev_pairs, "oolongbench/oolong-synth": rev_synth,
        "split": a.split, "files": files}, indent=1))
    print(f"wrote {len(files)} files; windows per length:",
          {n: sum(1 for k in seen if k[0] == n) for n in lens})


if __name__ == "__main__":
    main()
