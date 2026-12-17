#!/usr/bin/env python3
"""End-to-end comparison on official OOLONG-Pairs (Experiment A).

    python scripts/compare.py --pilot                 # 1 query x 1 context x all systems, about $1-3
    python scripts/compare.py                         # 3 exploratory contexts x 20 queries x all systems
    python scripts/compare.py --systems rlm direct --lens 32768 --queries 1 2 3

Resumable: finished (system, length, query) runs in results/runs.jsonl are skipped.
Audit: every run ever executed is also appended to results/audit.jsonl, which is never rewritten.
Runs excluded from the comparison (results/discarded/*.jsonl) are copied into the audit log with
their reason the first time this script runs; a rerun of an excluded instance is marked as such.
Spending: stops starting new runs once the money actually spent (results/runs.jsonl) reaches
--max-usd. Our system's reported cost also includes the cached classification pass, which is not paid again.
Run the holdout replay (PREREGISTRATION.md) BEFORE using 65536 / 131072 here.

WARNING: rlm executes Python code written by the model on this computer, in the official RLM
local REPL (restricted namespace, not a sandbox). Use --rlm-env docker to isolate it if Docker is
installed. codeact_gemini runs model code in an isolated process (oolong_pairs/sandbox.py).
"""
import argparse, hashlib, json, os, subprocess, sys, time, uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from oolong_pairs import data, records, llm
from oolong_pairs.records import LABELS

EXPLORATORY = [8192, 16384, 32768]
HOLDOUT = [65536, 131072]
DEFAULT_SYSTEMS = ["ours_10", "ours_full", "direct", "lambda_rlm", "rlm", "codeact_gemini"]


HARNESS_FILES = ["oolong_pairs/systems.py", "oolong_pairs/llm.py", "oolong_pairs/interpret.py", "oolong_pairs/routes.py",
                 "oolong_pairs/scorer.py", "oolong_pairs/sandbox.py", "oolong_pairs/sandbox_worker.py", "oolong_pairs/queries.py",
                 "oolong_pairs/retry.py", "scripts/compare.py", "scripts/classify.py", "third_party/lambda_rlm.py"]
EXCLUSION_REASON = ("harness defect: the harness version used then scored an empty model reply as a final answer and "
                    "did not record the API's finish reason, so the cause of the empty reply cannot be determined")


RETIRED = {"codeact": ("retired system variant: the text-block CodeAct interface, under which Gemini 4 Argon ended every "
                       "turn with MALFORMED_FUNCTION_CALL and returned no text; replaced by codeact_gemini (native tools). "
                       "Kept in the audit, not in any mean.")}
FROZEN = ROOT / "HARNESS_FROZEN.json"


def harness_version():
    h = hashlib.sha256()
    for f in HARNESS_FILES:
        h.update((ROOT / f).read_bytes())
    return h.hexdigest()[:12]


def init_audit(out: Path):
    """Create the append-only audit log once, from the existing records."""
    audit = out / "audit.jsonl"
    if audit.exists():
        return audit
    with open(audit, "w", encoding="utf-8") as f:
        if (out / "runs.jsonl").exists():
            for line in open(out / "runs.jsonl", encoding="utf-8"):
                f.write(json.dumps({"audit": "included", **json.loads(line)}) + "\n")
        for d in sorted((out / "discarded").glob("*.jsonl")) if (out / "discarded").exists() else []:
            for line in open(d, encoding="utf-8"):
                f.write(json.dumps({"audit": "excluded", "exclusion_reason": EXCLUSION_REASON,
                                    "evidence_file": f"discarded/{d.name}", **json.loads(line)}) + "\n")
    return audit


def mark_retired(out: Path, audit: Path):
    """Append one 'retired' audit entry per included run of a retired system (once)."""
    have = {(r["system"], r["len"], r["qid"], r.get("run_id"), r.get("time")) for r in map(json.loads, open(audit, encoding="utf-8"))
            if r.get("audit") == "retired"}
    if not (out / "runs.jsonl").exists():
        return
    with open(audit, "a", encoding="utf-8") as f:
        for line in open(out / "runs.jsonl", encoding="utf-8"):
            r = json.loads(line)
            key = (r["system"], r["len"], r["qid"], r.get("run_id"), r.get("time"))
            if r["system"] in RETIRED and key not in have:
                f.write(json.dumps({"audit": "retired", "retirement_reason": RETIRED[r["system"]], **r}) + "\n")


def excluded_instances(audit: Path):
    out = set()
    for line in open(audit, encoding="utf-8"):
        r = json.loads(line)
        if r.get("audit") == "excluded":
            out.add((r["system"], r["len"], r["qid"]))
    return out


def pass_usd(rows):
    seen, u = set(), llm.Usage()
    for r in rows.values():
        if r["call_id"] not in seen:
            seen.add(r["call_id"]); u.add(r["model"], r["batch_in_tok"], r["batch_out_tok"], r.get("attempts", 1))
    return u.usd


def load_instances(d, labels_dir, lens, qids, cheap_tag, strong_tag):
    out = []
    for n in lens:
        ctx = data.load_context(d, n)
        recs = records.parse_context(ctx["text"])                         # unlabeled column only
        rows = {}
        for tag in (cheap_tag, strong_tag):
            rr = {}
            for line in open(Path(labels_dir) / f"{tag}_{n}.jsonl", encoding="utf-8"):
                r = json.loads(line); rr[r["idx"]] = r
            assert len(rr) == len(recs), f"{tag}_{n}: classification pass incomplete"
            rows[tag] = rr
        qs = {int(it["id"]): it["question"] for it in data.load_official_pairs(d, n)}
        for qid in qids:
            out.append({"len": n, "qid": qid, "question": qs[qid], "context": ctx["text"], "records": recs,
                        "cheap_rows": rows[cheap_tag], "cheap_pass_usd": pass_usd(rows[cheap_tag]),
                        "strong_pass_usd": pass_usd(rows[strong_tag])})
    return out


def main(argv=None):
    if argv is None and not sys.flags.utf8_mode:    # rlms writes the context to disk with the platform encoding
        sys.exit(subprocess.call([sys.executable, "-X", "utf8", *sys.argv]))
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data"); ap.add_argument("--labels", default="labels")
    ap.add_argument("--out", default="results")
    ap.add_argument("--systems", nargs="+", default=DEFAULT_SYSTEMS)
    ap.add_argument("--lens", type=int, nargs="+", default=EXPLORATORY)
    ap.add_argument("--queries", type=int, nargs="+", default=list(range(1, 21)))
    ap.add_argument("--pilot", action="store_true", help="only context 8192, query 1")
    ap.add_argument("--allow-holdout", action="store_true")
    ap.add_argument("--allow-unfrozen", action="store_true", help="run even though the harness differs from HARNESS_FROZEN.json")
    ap.add_argument("--cheap", default="gemini-3.5-flash-lite"); ap.add_argument("--strong", default="gemini-4-argon")
    ap.add_argument("--max-usd", type=float, default=100.0, help="stop starting new runs once total spend reaches this")
    ap.add_argument("--per-run-usd", type=float, default=4.0, help="codeact: stop a run above this spend")
    ap.add_argument("--timeout-s", type=float, default=1200)
    ap.add_argument("--rlm-max-iter", type=int, default=30); ap.add_argument("--rlm-max-tokens", type=int, default=2_000_000)
    ap.add_argument("--rlm-env", default="local", choices=["local", "docker"])
    ap.add_argument("--codeact-max-iter", type=int, default=20)
    ap.add_argument("--exec-timeout-s", type=float, default=120, help="codeact_gemini: time limit per code execution")
    a = ap.parse_args(argv)
    if a.pilot:
        a.lens, a.queries = [8192], [1]
    if set(a.lens) & set(HOLDOUT) and not a.allow_holdout:
        sys.exit("65536/131072 are the preregistered holdout. Run the holdout replay first, then pass --allow-holdout.")
    from oolong_pairs.systems import SYSTEMS                               # imports rlms lazily per system
    unknown = set(a.systems) - set(SYSTEMS)
    if unknown:
        sys.exit(f"unknown systems {unknown}; choose from {list(SYSTEMS)}")
    llm.api_key()
    cfg = {"cheap": a.cheap, "strong": a.strong, "timeout_s": a.timeout_s, "per_run_usd": a.per_run_usd,
           "rlm_max_iter": a.rlm_max_iter, "rlm_max_tokens": a.rlm_max_tokens, "rlm_env": a.rlm_env,
           "codeact_max_iter": a.codeact_max_iter, "exec_timeout_s": a.exec_timeout_s}
    out = (ROOT / a.out) if not Path(a.out).is_absolute() else Path(a.out)
    (out / "answers").mkdir(parents=True, exist_ok=True); (out / "traces").mkdir(exist_ok=True)
    runs_path = out / "runs.jsonl"
    audit_path = init_audit(out)
    mark_retired(out, audit_path)
    excluded = excluded_instances(audit_path)
    hv = harness_version()
    if FROZEN.exists():
        frozen = json.loads(FROZEN.read_text())["harness_version"]
        if frozen != hv and not a.allow_unfrozen:
            sys.exit(f"The harness ({hv}) differs from the frozen version ({frozen}) in HARNESS_FROZEN.json. "
                     "Restore the frozen files, or pass --allow-unfrozen and document why.")
    done, spent = set(), 0.0
    if runs_path.exists():
        for line in open(runs_path, encoding="utf-8"):
            r = json.loads(line); done.add((r["system"], r["len"], r["qid"])); spent += r.get("usd_new", r["usd"])
    insts = load_instances(ROOT / a.data if not Path(a.data).is_absolute() else Path(a.data),
                           ROOT / a.labels if not Path(a.labels).is_absolute() else Path(a.labels),
                           a.lens, a.queries, "cheap", "strong")
    todo = [(i, s) for i in insts for s in a.systems if (s, i["len"], i["qid"]) not in done]
    print(f"{len(todo)} runs to do ({len(done)} already done); spent so far ${spent:.2f} of ${a.max_usd:.2f}")
    print(f"models: strong={a.strong} cheap={a.cheap}. Prices: {llm.PRICES}")
    for k, (inst, s) in enumerate(todo, 1):
        if spent >= a.max_usd:
            print(f"STOP: spend cap ${a.max_usd:.2f} reached (${spent:.2f}). Raise --max-usd to continue; finished runs are kept.")
            break
        tag = f"{s}_{inst['len']}_q{inst['qid']}"
        print(f"[{k}/{len(todo)}] {tag} ...", end=" ", flush=True)
        res = SYSTEMS[s](inst, cfg)
        spent += res.get("usd_new", res["usd"])      # ours: the cached classification pass is charged, not re-paid
        (out / "answers" / f"{tag}.txt").write_text(res.pop("answer"), encoding="utf-8")
        trace = res.pop("trace", None)
        if trace is not None:
            (out / "traces" / f"{tag}.json").write_text(json.dumps(trace, indent=1, default=str), encoding="utf-8")
        row = {"system": s, "len": inst["len"], "qid": inst["qid"], "strong": a.strong, "cheap": a.cheap,
               "time": time.strftime("%Y-%m-%d %H:%M:%S"), "run_id": uuid.uuid4().hex[:12], "harness_version": hv, **res}
        if (s, inst["len"], inst["qid"]) in excluded:
            row["rerun_of_excluded_run"] = True
        with open(runs_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, default=str) + "\n")
        with open(audit_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"audit": "included", **row}, default=str) + "\n")
        lam = res.get("lambda_rlm", {}).get("diagnosis", {})
        print(f"{res['status']}  ${res['usd']:.4f}  {res['latency_s']}s  pairs={res.get('n_pairs_parsed')}"
              + (f"  ({res['error'][:160]})" if res.get("error") else "")
              + (f"  [λ-RLM task={lam.get('task_type')}; {lam.get('category')}]" if lam else ""))
    print(f"\nTotal spend recorded: ${spent:.2f}. Next: python scripts/report.py")


if __name__ == "__main__":
    main()
