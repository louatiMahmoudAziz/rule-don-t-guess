#!/usr/bin/env python3
"""Score results/runs.jsonl against the official gold answers and write results/REPORT.md.

    python scripts/report.py

Experiment A: end-to-end systems (live runs). Experiment B: internal variants of our system
computed from the cached real predictions (no new API calls; costs from logged tokens).
Everything is descriptive: contexts share question texts, so no p-values are reported.
"""
import argparse, importlib.util, json, sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from oolong_pairs import data, scorer, queries, interpret, llm
from oolong_pairs.routes import Workspace, Contract, Costs, run
from oolong_pairs.records import FAIL

ORDER = ["ours_10", "ours_full", "direct", "lambda_rlm", "rlm", "codeact_gemini"]
NAMES = {"ours_10": "Ours (rule generator, 10% verification budget)", "ours_full": "Ours (rule generator, unlimited budget)",
         "direct": "Base model, whole context in prompt", "lambda_rlm": "λ-RLM (official code)",
         "rlm": "RLM (official rlms 0.1.3)", "codeact_gemini": "CodeAct-style agent adapted to Gemini (our implementation)"}


def _trace_calls(trace):
    if isinstance(trace, dict):
        return list(trace.get("calls") or [])
    if isinstance(trace, list):
        return [c for st in trace if isinstance(st, dict) for c in st.get("calls", [])]
    return []


def cost_basis(r, out):
    """(usd, basis). Runs recorded before the cache-aware correction are recomputed from their trace's
    per-call usage when every call is traced; otherwise their list-price figure is an upper bound."""
    if r["usage"].get("cost_basis") == "cache-aware":
        return r["usd"], "cache-aware"
    tp = out / "traces" / f"{r['system']}_{r['len']}_q{r['qid']}.json"
    calls = _trace_calls(json.loads(tp.read_text(encoding="utf-8"))) if tp.exists() else []
    calls = [c for c in calls if isinstance(c.get("usage"), dict) and not c.get("error")]
    if not calls:
        return r["usd"], "list price (cache not recorded; upper bound)"
    traced_in = 0
    usd = 0.0
    for c in calls:
        u = c["usage"]
        if "promptTokenCount" in u or "totalTokenCount" in u:       # REST record
            tin, tout, k = u.get("promptTokenCount", 0), u.get("candidatesTokenCount", 0) + u.get("thoughtsTokenCount", 0), u.get("cachedContentTokenCount", 0)
        else:                                                       # rlms record
            tin, tout, k = u.get("prompt", 0), u.get("candidates", 0) + u.get("thoughts", 0), u.get("cached", 0)
        traced_in += tin
        usd += llm.price_of(c["model"], tin, tout, k)
    recorded_live_in = sum(v["in_tok"] for v in r["usage"]["by_model"].values())
    charged_cached_pass = r["usd"] - r.get("usd_new", r["usd"])          # ours: the cached classification pass
    if r.get("usd_new") is not None:
        recorded_live_in -= sum(v["in_tok"] for m, v in r["usage"]["by_model"].items() if m != r["strong"])
    if traced_in != recorded_live_in:
        return r["usd"], "list price (trace incomplete; upper bound)"
    return round(usd + charged_cached_pass, 6), "cache-aware (recomputed from trace)"


def family(qid):
    Q = queries.QUERIES[qid]
    roles = [r for r in (Q.a, Q.b) if r]
    tags = []
    if any(r.date_rules for r in roles):
        tags.append("date")
    if any(x.op == "==" for r in roles for x in r.atoms):
        tags.append("exactly")
    if any(x.op == ">=" and x.n >= 2 for r in roles for x in r.atoms):
        tags.append("at least 2")
    return ("both users" if Q.b is None else "one / other") + (" + " + ", ".join(tags) if tags else "")


def load_trace(out, r):
    tp = out / "traces" / f"{r['system']}_{r['len']}_q{r['qid']}.json"
    return json.loads(tp.read_text(encoding="utf-8")) if tp.exists() else None


RISKY = {"os module": r"\bimport os\b|\bos\.", "environment": r"environ|getenv", "subprocess": r"subprocess|os\.system|popen",
         "network": r"socket|urllib|requests|http\.client|httpx", "file open": r"\bopen\(", "eval/exec": r"\beval\(|\bexec\("}


def gold_sets(d, lens):
    return {(n, int(it["id"])): scorer.parse_pairs(it["answer"]) for n in lens for it in data.load_official_pairs(d, n)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", default="data"); ap.add_argument("--labels", default="labels")
    ap.add_argument("--out", default="results")
    ap.add_argument("--lens", type=int, nargs="*", help="only these context lengths (default: all present)")
    a = ap.parse_args()
    d, out = ROOT / a.data, ROOT / a.out
    all_runs = [json.loads(l) for l in open(out / "runs.jsonl", encoding="utf-8")]
    runs = [r for r in all_runs if r["system"] in ORDER]           # retired variants are listed, not averaged
    if a.lens:
        runs = [r for r in runs if r["len"] in a.lens]
    lens = sorted({r["len"] for r in runs})
    gold = gold_sets(d, lens)
    for r in runs:
        ans = (out / "answers" / f"{r['system']}_{r['len']}_q{r['qid']}.txt").read_text(encoding="utf-8")
        p, rc, f = scorer.prf(scorer.parse_pairs(ans), gold[(r["len"], r["qid"])])
        r.update(P=p, R=rc, F1=f, n_pairs=len(scorer.parse_pairs(ans)))
        usd, basis = cost_basis(r, out)
        if basis != "cache-aware" and r.get("usd_new") is not None:
            r["usd_new"] = round(r["usd_new"] - (r["usd"] - usd), 6)
        r["usd_recorded"], r["usd"], r["cost_basis"] = r["usd"], usd, basis
    L = []
    o = lambda s="": (print(s), L.append(s))
    o("# OOLONG-Pairs comparison report\n")
    o(f"Runs: {len(runs)}. Models: strong `{runs[0]['strong']}`, cheap `{runs[0]['cheap']}`. Prices (USD per 1M tokens, in/out incl. thinking): "
      + ", ".join(f"{m} {p['in']}/{p['out']}" for m, p in llm.PRICES.items()) + ".")
    o("Failed or limit-stopped runs are scored as returned (an empty answer scores 0) and stay in every mean.")
    bases = defaultdict(int)
    for r in runs:
        bases[r["cost_basis"]] += 1
    o("Cost basis: input tokens served from Gemini's automatic context cache are priced at the cached rate. "
      + "; ".join(f"{n} runs {b}" for b, n in sorted(bases.items())) + ".\n")

    systems = [s for s in ORDER if any(r["system"] == s for r in runs)]
    keyset = None
    for s in systems:
        ks = {(r["len"], r["qid"]) for r in runs if r["system"] == s}
        keyset = ks if keyset is None else keyset & ks
    o(f"## Experiment A: end to end ({len(keyset)} (context, query) instances completed by every system)\n")
    by = defaultdict(dict)
    for r in runs:
        if (r["len"], r["qid"]) in keyset:
            by[r["system"]][(r["len"], r["qid"])] = r
    o("| System | Mean pair-F1 | Precision | Recall | Attributed $ / query | Actually spent $ (total) | Median latency (s) | Not ok |")
    o("|---|---|---|---|---|---|---|---|")
    for s in systems:
        rs = list(by[s].values())
        bad = sum(r["status"] != "ok" for r in rs)
        o(f"| {NAMES[s]} | {mean(r['F1'] for r in rs):.3f} | {mean(r['P'] for r in rs):.3f} | {mean(r['R'] for r in rs):.3f} | "
          f"{mean(r['usd'] for r in rs):.4f} | {sum(r.get('usd_new', r['usd']) for r in rs):.4f} | {median(r['latency_s'] or 0 for r in rs):.1f} | {bad} |")
    o("\n*Attributed* cost is every token the answer depends on, priced at list prices. For our system it includes the "
      "cached cheap classification pass, charged in full to each query although it was paid once; *actually spent* is "
      "the money the runs in this table cost. For every other system the two are equal. Our latency likewise adds the "
      "logged latency of the cached pass (summed batch by batch) to the live wall-clock time.")
    o("\nMean pair-F1 by context length:\n")
    o("| System | " + " | ".join(str(n) for n in lens) + " |")
    o("|---|" + "---|" * len(lens))
    for s in systems:
        o(f"| {NAMES[s]} | " + " | ".join(
            (f"{mean(r['F1'] for k, r in by[s].items() if k[0] == n):.3f}" if any(k[0] == n for k in by[s]) else "-") for n in lens) + " |")
    if "ours_10" in by:
        o("\nPaired with Ours (10%), per instance (descriptive):\n")
        o("| Baseline | Mean F1 difference (ours − baseline) | Ours better / tie / worse | Attributed-cost ratio (baseline / ours) |")
        o("|---|---|---|---|")
        for s in systems:
            if s == "ours_10":
                continue
            diffs = [by["ours_10"][k]["F1"] - by[s][k]["F1"] for k in keyset]
            cr = sum(by[s][k]["usd"] for k in keyset) / max(1e-12, sum(by["ours_10"][k]["usd"] for k in keyset))
            o(f"| {NAMES[s]} | {mean(diffs):+.3f} | {sum(x > 1e-9 for x in diffs)} / {sum(abs(x) <= 1e-9 for x in diffs)} / {sum(x < -1e-9 for x in diffs)} | {cr:.1f}× |")
    import re as _re
    insts = sorted(keyset)
    o("\n### Per-query pair-F1\n")
    o("| Context | Query | Predicate family | Gold pairs | " + " | ".join(NAMES[s].split(" (")[0] + (" 10%" if s == "ours_10" else " full" if s == "ours_full" else "") for s in systems) + " |")
    o("|---|---|---|---|" + "---|" * len(systems))
    for k in insts:
        o(f"| {k[0]} | {k[1]} | {family(k[1])} | {len(gold[k])} | " + " | ".join(f"{by[s][k]['F1']:.3f}" for s in systems) + " |")
    o("\n### Per-query precision / recall\n")
    o("| Context | Query | " + " | ".join(s for s in systems) + " |")
    o("|---|---|" + "---|" * len(systems))
    for k in insts:
        o(f"| {k[0]} | {k[1]} | " + " | ".join(f"{by[s][k]['P']:.2f} / {by[s][k]['R']:.2f}" for s in systems) + " |")

    o("\n### Tokens and cost (totals over the instances above)\n")
    o("| System | API calls | Input tokens | of which cached | Output tokens (incl. thinking) | Attributed $ | Actually spent $ | Cost basis |")
    o("|---|---|---|---|---|---|---|---|")
    for s in systems:
        rs = list(by[s].values())
        tot = defaultdict(int)
        for r in rs:
            for v in r["usage"]["by_model"].values():
                tot["calls"] += v["calls"]; tot["in"] += v["in_tok"]; tot["out"] += v["out_tok"]; tot["cached"] += v.get("cached_in_tok", 0)
        b = sorted({r["cost_basis"] for r in rs})
        o(f"| {s} | {tot['calls']} | {tot['in']:,} | {tot['cached']:,} | {tot['out']:,} | {sum(r['usd'] for r in rs):.4f} | "
          f"{sum(r.get('usd_new', r['usd']) for r in rs):.4f} | {'; '.join(b)} |")
    o("\nFor our system the token totals include the cached cheap classification pass charged to each query "
      "(attributed, not re-paid).")

    o("\n### Latency (seconds)\n")
    o("| System | Median | Max | Total | What is measured |")
    o("|---|---|---|---|---|")
    for s in systems:
        rs = list(by[s].values())
        lat = [r["latency_s"] or 0 for r in rs]
        if s.startswith("ours"):
            what = (f"live {median(r.get('latency_live_s') or 0 for r in rs):.1f} median (interpretation + verification) "
                    f"+ reconstructed {median(r.get('latency_cached_classification_s') or 0 for r in rs):.1f} median "
                    "(logged batch latencies of the cached classification pass, summed sequentially)")
        else:
            what = "live wall-clock"
        o(f"| {s} | {median(lat):.1f} | {max(lat):.1f} | {sum(lat):.1f} | {what} |")

    o("\n### Execution details per run\n")
    o("| System | Context | Query | Status | Steps | API calls | Output tokens | Notes |")
    o("|---|---|---|---|---|---|---|---|")
    for s in systems:
        for k in insts:
            r = by[s][k]
            calls = sum(v["calls"] for v in r["usage"]["by_model"].values())
            outt = sum(v["out_tok"] for v in r["usage"]["by_model"].values())
            steps, notes = "-", []
            if s == "rlm":
                steps = r.get("iterations")
                sub = r["usage"]["by_model"].get(r["cheap"], {}).get("calls", 0)
                notes.append(f"{sub} sub-calls to {r['cheap']}")
            elif s == "codeact_gemini":
                steps = r.get("iterations"); notes.append(f"ended by {r.get('ended_by')}")
                if r.get("sandbox_restarts"):
                    notes.append(f"{r['sandbox_restarts']} sandbox restarts")
            elif s == "lambda_rlm":
                dg = (r.get("lambda_rlm") or {}).get("diagnosis") or {}
                notes.append(f"task type {dg.get('task_type', 'not recorded')}")
            elif s == "direct":
                notes.append(f"finish {r.get('finish_reason')}")
            elif s.startswith("ours"):
                steps = r.get("steps"); notes.append(f"{r.get('verified')} records verified")
            if r.get("error"):
                notes.append(f"error: {r['error'][:160]}")
            o(f"| {s} | {k[0]} | {k[1]} | {r['status']} | {steps} | {calls} | {outt:,} | {'; '.join(notes)} |")

    bad = [r for s in systems for r in by[s].values() if r["status"] != "ok"]
    o("\n### Execution failures\n")
    if not bad:
        o("None.")
    for r in bad:
        o(f"- `{r['system']}` context {r['len']} query {r['qid']}: status `{r['status']}`. {r.get('error') or ''}"
          + (f" Diagnosis: {r['empty_reply_diagnosis']}." if r.get("empty_reply_diagnosis") else ""))

    rl = [r for r in by.get("rlm", {}).values()]
    if rl:
        o("\n### Isolation audit of RLM's model-written code (official local REPL, not sandboxed)\n")
        o("Counts of code blocks that use each capability, per run. Any non-zero count deserves a look at the trace.\n")
        o("| Context | Query | Code blocks | " + " | ".join(RISKY) + " |")
        o("|---|---|---|" + "---|" * len(RISKY))
        for r in rl:
            tr = load_trace(out, r) or {}
            its = tr.get("iterations", tr) if isinstance(tr, dict) else tr
            blocks = [c for it in (its or []) if isinstance(it, dict) for c in it.get("code", [])]
            o(f"| {r['len']} | {r['qid']} | {len(blocks)} | " + " | ".join(str(sum(1 for b in blocks if _re.search(pat, b))) for pat in RISKY.values()) + " |")

    ours = [r for r in runs if r["system"].startswith("ours")]
    if ours:
        ok = [r for r in ours if r.get("spec")]
        right = [r for r in ok if r["spec"] == repr(interpret.canonical(queries.QUERIES[r["qid"]]))]
        o(f"\nInterpretQuery: {len(right)} of {len(ours)} runs produced a spec identical to the hand-written one; "
          f"{len(ours) - len(ok)} failed to produce a valid spec. Wrong specs: "
          + (", ".join(sorted({f"Q{r['qid']}" for r in ok if r not in right})) or "none") + ".")
        o("\n| Query | Expected specification (hand-written) | Ours 10% | Ours full |")
        o("|---|---|---|---|")
        for qid in sorted({r["qid"] for r in ours}):
            exp = repr(interpret.canonical(queries.QUERIES[qid]))
            cells = []
            for sysname in ("ours_10", "ours_full"):
                rr_ = [r for r in ours if r["system"] == sysname and r["qid"] == qid]
                cells.append("-" if not rr_ else ("correct" if rr_[0].get("spec") == exp else f"WRONG: `{rr_[0].get('spec')}`"
                                                  if rr_[0].get("spec") else f"failed: {rr_[0].get('error')}"))
            o(f"| {qid} | `{exp}` | {cells[0]} | {cells[1]} |")
        lat = [r for r in ours if r.get("latency_live_s") is not None]
        if lat:
            o(f"Ours latency = live part (interpretation + verification, median {median(r['latency_live_s'] for r in lat):.1f}s) "
              f"+ the measured latency of the cached cheap classification pass summed batch by batch "
              f"(median {median(r['latency_cached_classification_s'] for r in lat):.1f}s); its cost is charged in full to every query.")

    audit = [json.loads(l) for l in open(out / "audit.jsonl", encoding="utf-8")] if (out / "audit.jsonl").exists() else []
    if not audit and (out / "discarded").exists():       # before the audit log existed
        for f in sorted((out / "discarded").glob("*.jsonl")):
            audit += [{"audit": "excluded", "evidence_file": f"discarded/{f.name}", **json.loads(l)} for l in open(f, encoding="utf-8")]
    excl = [r for r in audit if r.get("audit") == "excluded"]
    retired = [r for r in audit if r.get("audit") == "retired"]
    if audit:
        n_exec = sum(1 for r in audit if r.get("audit") in ("included", "excluded"))
        o(f"\n### Audit\n\n{n_exec} runs executed in total; {len(runs)} are in this report; {len(excl)} excluded for a harness "
          f"defect; {len(retired)} belong to a retired system variant.")
    if retired:
        o("\nRuns of retired system variants (kept in `audit.jsonl`, not used in any mean):\n")
        for r in retired:
            o(f"- `{r['system']}` context {r['len']} query {r['qid']} ({r['time']}): status `{r['status']}`"
              + (f", {r['error']}" if r.get("error") else "") + f". {r['retirement_reason']}")
    if excl:
        o("\nExcluded runs (kept in `audit.jsonl`, not used in any mean):\n")
        for r in excl:
            o(f"- `{r['system']}` context {r['len']} query {r['qid']} ({r['time']}): recorded status `{r['status']}`, "
              f"{sum(v['out_tok'] for v in r['usage']['by_model'].values())} output tokens, ${r['usd']:.4f}. "
              f"Reason: {r.get('exclusion_reason', 'harness defect (empty reply scored as an answer)')}."
              + (f" Evidence: `{r['evidence_file']}`." if r.get("evidence_file") else ""))
        reruns = [r for r in runs if r.get("rerun_of_excluded_run")]
        for r in reruns:
            o(f"- Rerun included instead: `{r['system']}` context {r['len']} query {r['qid']} ({r['time']}, run `{r.get('run_id')}`), "
              f"status `{r['status']}`" + (f", {r['error']}" if r.get("error") else "") + ".")

    lam = [r for r in runs if r["system"] == "lambda_rlm"]
    if lam:
        o("\n### λ-RLM diagnostics\n")
        o("| Context | Query | Task type selected | Question in answering prompt | Pairs parsed / gold | Category |")
        o("|---|---|---|---|---|---|")
        for r in lam:
            dg = (r.get("lambda_rlm") or {}).get("diagnosis")
            if not dg:
                o(f"| {r['len']} | {r['qid']} | not recorded (run predates instrumentation) | - | {r['n_pairs']} / {len(gold[(r['len'], r['qid'])])} | - |")
                continue
            q = dg["question_in_answering_prompts"]
            o(f"| {r['len']} | {r['qid']} | {dg['task_type']} | {'yes' if q and all(q) else ('partly' if any(q) else 'no')} | "
              f"{r['n_pairs']} / {len(gold[(r['len'], r['qid'])])} | {dg['category']} |")
    ca = [r for r in runs if r["system"] == "codeact_gemini"]
    if ca:
        o("\n### CodeAct-style agent (Gemini tools) diagnostics\n")
        for r in ca:
            tr = {}
            tp = out / "traces" / f"codeact_gemini_{r['len']}_q{r['qid']}.json"
            if tp.exists():
                tr = json.loads(tp.read_text(encoding="utf-8"))
            n_py = sum(1 for st in tr for c in st.get("tool_calls", []) if c["name"] == "run_python") if isinstance(tr, list) else "?"
            o(f"- context {r['len']} query {r['qid']}: status `{r['status']}`, ended by `{r.get('ended_by')}`, "
              f"{r.get('iterations')} turns, {n_py} run_python calls, {r.get('sandbox_restarts', 0)} sandbox restarts, "
              f"{r['n_pairs']} pairs parsed / {len(gold[(r['len'], r['qid'])])} gold"
              + (f", empty reply: {r['empty_reply_diagnosis']}" if r.get("empty_reply_diagnosis") else "") + ".")
    o("\n## Experiment B: what the route generator adds (cached predictions, hand-written specs, no new calls)\n")
    rr = importlib.util.spec_from_file_location("run_routes", ROOT / "scripts" / "run_routes.py")
    run_routes = importlib.util.module_from_spec(rr); rr.loader.exec_module(run_routes)
    o("| Context | Variant | Mean pair-F1 | Est. $ / query |")
    o("|---|---|---|---|")
    perq_tables = []
    for n in lens:
        users, dates, texts, gold_l, cache = run_routes.load_real(d, ROOT / a.labels, n, "cheap", "strong")
        N = len(users)
        usd = {}
        for tag in ("cheap", "strong"):
            rows = {json.loads(l)["idx"]: json.loads(l) for l in open(ROOT / a.labels / f"{tag}_{n}.jsonl", encoding="utf-8")}
            seen, u = set(), llm.Usage()
            for r in rows.values():
                if r["call_id"] not in seen:
                    seen.add(r["call_id"]); u.add(r["model"], r["batch_in_tok"], r["batch_out_tok"])
            usd[tag] = u.usd
        per_s = usd["strong"] / N
        sem = queries.Semantics()
        Q = list(queries.QUERIES.values())
        f_c = mean(run_routes.fixed_plan_f1(q, users, dates, cache["cheap"][0], gold_l, sem) for q in Q)
        strong_l = [s if s != FAIL else c for s, c in zip(cache["strong"][0], cache["cheap"][0])]
        f_s = mean(run_routes.fixed_plan_f1(q, users, dates, strong_l, gold_l, sem) for q in Q)
        nv = round(0.10 * N)
        f_cas = mean(run_routes.fixed_plan_f1(q, users, dates, run_routes.cascade_labels(cache, nv), gold_l, sem) for q in Q)
        rows_out = [("Cheap model only, fixed pipeline", f_c, usd["cheap"]), ("Strong model only, fixed pipeline", f_s, usd["strong"]),
                    ("Confidence cascade, 10% verified", f_cas, usd["cheap"] + nv * per_s)]
        for label, frac in (("Rule generator, 10% budget", 0.10), ("Rule generator, unlimited budget", 1.0)):
            fs, cs = [], []
            for q in Q:
                ws = Workspace(q, users, dates, texts, sem)
                run(ws, Contract(usd["cheap"] + frac * N * per_s + 1e-6), cache, Costs(usd["cheap"] / N, per_s))
                fs.append(run_routes.score(ws, users, dates, gold_l)[0][2]); cs.append(usd["cheap"] + ws.calls["strong"] * per_s)
            rows_out.append((label, mean(fs), mean(cs)))
        for label, f, c in rows_out:
            o(f"| {n} | {label} | {f:.3f} | {c:.4f} |")
        perq = {}
        for q in Q:
            row = [run_routes.fixed_plan_f1(q, users, dates, cache["cheap"][0], gold_l, sem),
                   run_routes.fixed_plan_f1(q, users, dates, run_routes.cascade_labels(cache, nv), gold_l, sem)]
            for frac in (0.10, 1.0):
                ws = Workspace(q, users, dates, texts, sem)
                run(ws, Contract(usd["cheap"] + frac * N * per_s + 1e-6), cache, Costs(usd["cheap"] / N, per_s))
                row.append(run_routes.score(ws, users, dates, gold_l)[0][2])
            row.append(run_routes.fixed_plan_f1(q, users, dates, strong_l, gold_l, sem))
            perq[q.qid] = row
        perq_tables.append((n, perq))
    for n, perq in perq_tables:
        o(f"\nPer query, context {n} (pair-F1):\n")
        o("| Query | Predicate family | Cheap only | Confidence cascade 10% | Rule generator 10% | Rule generator unlimited | Strong only |")
        o("|---|---|---|---|---|---|---|")
        for qid, row in sorted(perq.items()):
            o(f"| {qid} | {family(qid)} | " + " | ".join(f"{x:.3f}" for x in row) + " |")
    o("\nExperiment B replays the cached strong-model labels; Experiment A's verification calls the strong model live, "
      "5 records per call. The same record can receive a different label in the two, so our end-to-end F1 can differ "
      "from the matching Experiment B row on the same query.")
    o("\nExperiment B strong-model costs are pro-rated from the batched strong pass (25 records per call); live verification "
      "in Experiment A uses 5 records per call, so its real cost per record is higher.")
    (out / "REPORT.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"\nwrote {out / 'REPORT.md'}")


if __name__ == "__main__":
    main()
