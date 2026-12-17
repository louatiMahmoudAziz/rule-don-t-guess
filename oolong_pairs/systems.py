"""The systems compared end to end on OOLONG-Pairs.

Every system receives the same two inputs: the unlabeled context text and the official question
text. Every system's answer is a block of text parsed by the same scorer. Every model call is
counted (input tokens, output tokens including thinking) and priced with llm.PRICES.

  direct      base model: context + question in one prompt (strong model), as in the RLM paper
  codeact     CodeAct-style agent: context in the prompt, a persistent Python tool, no sub-LM calls
              (our implementation of the paper's description; their prompt is not published)
  rlm         official RLM (`rlms==0.1.3`), root = strong model, sub-calls = cheap model, depth 1
  lambda_rlm  official λ-RLM file (third_party/lambda_rlm.py, unmodified), strong model
  ours        InterpretQuery (strong) + rule-based route generator: cheap classification,
              impact-aware strong verification, deterministic aggregation and pair construction
"""
from __future__ import annotations
import contextvars
import hashlib
import importlib.util
import json
import re
import sys
import threading
import time
from pathlib import Path

from . import llm, interpret, routes, scorer
from .records import FAIL, LABELS, Record
from .routes import Workspace, Contract, Costs, generate_routes, select, execute, status

ROOT = Path(__file__).resolve().parents[1]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m                          # dataclasses in the loaded file need this
    spec.loader.exec_module(m)
    return m


CLASSIFY = _load("classify_script", ROOT / "scripts" / "classify.py")     # the frozen prompt and parser


def _result(answer="", usage=None, t0=None, status="ok", error=None, **extra):
    usage = usage or llm.Usage()
    if status == "ok" and not str(answer or "").strip():
        status, error = "empty", error or "the system returned an empty answer"
    parsed = sorted(scorer.parse_pairs(str(answer or "")))
    extra.setdefault("answer_chars", len(str(answer or "")))
    extra.setdefault("n_pairs_parsed", len(parsed))
    extra.setdefault("parsed_head", [list(x) for x in parsed[:5]])
    return {"status": status, "answer": answer or "", "usage": usage.to_dict(), "usd": round(usage.usd, 6),
            "latency_s": round(time.perf_counter() - t0, 2) if t0 else None, "error": error, **extra}


# ------------------------------------------------------------------------------ direct
def run_direct(inst, cfg):
    t0, usage = time.perf_counter(), llm.Usage()
    with llm.recording() as calls:
        try:
            text, finish = llm.generate(cfg["strong"], inst["context"] + "\n" + inst["question"], usage=usage)
            extra = {"finish_reason": finish}
            if not text.strip():
                extra["empty_reply_diagnosis"] = llm.classify_empty(calls)
            return _result(text, usage, t0, trace={"calls": calls}, **extra)
        except Exception as e:
            return _result("", usage, t0, "failed", repr(e), trace={"calls": calls})


# ------------------------------------------------------------------------------ codeact
CODEACT_SYSTEM = """You are a helpful assistant that solves tasks by thinking and executing Python code.
To run code, write it in a ```python code block. It runs in a persistent Python environment and you will see
what it prints. Only printed output is shown to you. The environment has no internet access and no access to
other language models.
When you are confident in your final answer, call final_answer(text) inside a ```python block, where text is
the complete answer to the user's question."""
_PY = re.compile(r"```python\s*\n(.*?)\n```", re.S)


def run_codeact(inst, cfg):
    from rlm.environments.local_repl import LocalREPL        # same restricted namespace as RLM's REPL
    t0, usage = time.perf_counter(), llm.Usage()
    repl = LocalREPL()
    box = {}
    repl.globals["final_answer"] = lambda text: box.setdefault("answer", str(text))
    msgs = [{"role": "user", "content": inst["context"] + "\n" + inst["question"]}]
    trace = []

    def done(answer, status="ok", error=None, **kw):
        kw.setdefault("ended_by", "final_answer" if "answer" in box else ("reply_without_code" if status == "ok" else status))
        return _result(answer, usage, t0, status, error, trace=trace, **kw)

    with llm.recording() as calls:
        try:
            for it in range(cfg["codeact_max_iter"]):
                if time.perf_counter() - t0 > cfg["timeout_s"] or usage.usd > cfg["per_run_usd"]:
                    return done(box.get("answer", ""), "limit", "time or spend limit reached", iterations=it)
                n_before = len(calls)
                text, finish = llm.generate(cfg["strong"], msgs, system=CODEACT_SYSTEM, usage=usage)
                trace.append({"iter": it, "response": text[:4000], "finish_reason": finish, "calls": calls[n_before:]})
                if not text.strip():                               # three empty replies in a row: give up
                    why = llm.classify_empty(calls[n_before:])
                    return done(box.get("answer", ""), "failed", f"empty model reply: {why}", iterations=it + 1,
                                empty_reply_diagnosis=why)
                msgs.append({"role": "assistant", "content": text})
                blocks = _PY.findall(text)
                if not blocks:                                     # a reply without code is the answer
                    return done(text, iterations=it + 1)
                outs = []
                for code in blocks:
                    r = repl.execute_code(code)
                    out = (r.stdout + ("\n" + r.stderr if r.stderr else ""))
                    outs.append(out[:20000] + (f"... [{len(out) - 20000} chars truncated]" if len(out) > 20000 else ""))
                    if "answer" in box:
                        return done(box["answer"], iterations=it + 1)
                msgs.append({"role": "user", "content": "Execution output:\n" + "\n---\n".join(outs)})
                trace[-1]["output"] = msgs[-1]["content"][:4000]
            return done(box.get("answer", ""), "limit", "max iterations", iterations=cfg["codeact_max_iter"])
        except Exception as e:
            return done(box.get("answer", ""), "failed", repr(e))
        finally:
            repl.cleanup()


# ------------------------------------------------------------------------------ CodeAct-style agent adapted to Gemini
# Same method as run_codeact (code as the action, context in the prompt, no sub-LM calls, same model,
# limits and budget). Only the interface changes: the text-block protocol made Gemini 4 Argon end every
# turn with MALFORMED_FUNCTION_CALL (pilot, 25 Nov 2026), so code execution and answer submission are
# offered as native function-calling tools, and the code runs in an isolated process (sandbox.py).
CODEACT_GEMINI_SYSTEM = """You are a helpful assistant that solves tasks by thinking and executing Python code.
To run code, call the run_python tool. It runs in a persistent Python environment and you will see
what it prints. Only printed output is shown to you. The environment has no internet access and no access to
other language models.
When you are confident in your final answer, call the submit_answer tool with the complete answer to the user's question."""
CODEACT_TOOLS = [{"functionDeclarations": [
    {"name": "run_python", "description": "Execute Python code in a persistent Python environment and return what it prints.",
     "parameters": {"type": "OBJECT", "properties": {"code": {"type": "STRING", "description": "Python code to execute."}},
                    "required": ["code"]}},
    {"name": "submit_answer", "description": "Submit the complete final answer to the user's question. Ends the task.",
     "parameters": {"type": "OBJECT", "properties": {"answer": {"type": "STRING", "description": "The complete final answer."}},
                    "required": ["answer"]}}]}]


def run_codeact_gemini(inst, cfg):
    from .sandbox import Sandbox
    t0, usage = time.perf_counter(), llm.Usage()
    sb = Sandbox(exec_timeout_s=cfg.get("exec_timeout_s", 120))
    contents = [{"role": "user", "parts": [{"text": inst["context"] + "\n" + inst["question"]}]}]
    trace = []

    def done(answer, status="ok", error=None, **kw):
        kw.setdefault("sandbox_restarts", sb.restarts)
        return _result(answer, usage, t0, status, error, trace=trace, **kw)

    with llm.recording() as calls:
        try:
            for it in range(cfg["codeact_max_iter"]):
                if time.perf_counter() - t0 > cfg["timeout_s"] or usage.usd > cfg["per_run_usd"]:
                    return done("", "limit", "time or spend limit reached", iterations=it, ended_by="limit")
                n_before = len(calls)
                content, finish, text, fcalls = llm.generate_turn(cfg["strong"], contents, CODEACT_GEMINI_SYSTEM,
                                                                  CODEACT_TOOLS, usage)
                step = {"iter": it, "finish_reason": finish, "text": text[:4000],
                        "tool_calls": [{"name": f.get("name"), "args": {k: str(v)[:4000] for k, v in (f.get("args") or {}).items()}}
                                       for f in fcalls], "calls": calls[n_before:]}
                trace.append(step)
                if not text.strip() and not fcalls:
                    why = llm.classify_empty(calls[n_before:])
                    return done("", "failed", f"empty model reply: {why}", iterations=it + 1,
                                empty_reply_diagnosis=why, ended_by="empty_reply")
                contents.append(content)                       # unchanged, keeps thought signatures
                if not fcalls:                                 # a reply without a tool call is the answer
                    return done(text, iterations=it + 1, ended_by="reply_without_tool_call")
                responses, outputs = [], []
                for f in fcalls:
                    name, args = f.get("name"), f.get("args") or {}
                    if name == "submit_answer":
                        return done(str(args.get("answer", "")), iterations=it + 1, ended_by="submit_answer")
                    if name == "run_python":
                        r = sb.run(str(args.get("code", "")))
                        out = r["stdout"] + (("\n" + r["stderr"]) if r["stderr"] else "")
                        out = out[:20000] + (f"... [{len(out) - 20000} chars truncated]" if len(out) > 20000 else "")
                        resp = {"output": out}
                        outputs.append({"timed_out": r["timed_out"], "restarted": r["restarted"], "output": out[:4000]})
                    else:
                        resp = {"error": f"unknown tool {name!r}"}
                        outputs.append({"error": resp["error"]})
                    fr = {"name": name, "response": resp}
                    if f.get("id"):
                        fr["id"] = f["id"]
                    responses.append({"functionResponse": fr})
                step["tool_outputs"] = outputs
                contents.append({"role": "user", "parts": responses})
            return done("", "limit", "max iterations", iterations=cfg["codeact_max_iter"], ended_by="max_iterations")
        except Exception as e:
            return done("", "failed", repr(e), ended_by="exception")
        finally:
            sb.close()


# ------------------------------------------------------------------------------ RLM / λ-RLM usage capture
_LOCK = threading.Lock()
_ACTIVE: list = []          # usage collectors of the run in progress (one at a time)
_CALLS: list = []           # call-record lists of the run in progress
_QUESTION = {"text": None}  # the run's question, to check whether it reaches each prompt
_CUR = contextvars.ContextVar("route_pilot_call", default=None)
RESPONSE_KEEP = {"value": 4000}


def _flatten(prompt) -> str:
    if isinstance(prompt, str):
        return prompt
    if isinstance(prompt, list):
        return "\n".join(str(m.get("content", "")) for m in prompt if isinstance(m, dict))
    return str(prompt)


def _new_record(client, prompt, model):
    text = _flatten(prompt)
    q = (_QUESTION["text"] or "").strip()
    rec = {"api": "rlms-gemini", "model": model or client.model_name, "prompt_chars": len(text),
           "prompt_sha256": hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()[:16],
           "prompt_head": text[:300], "prompt_tail": text[-300:],
           "contains_question": bool(q) and q in text}
    with _LOCK:
        for c in _CALLS:
            c.append(rec)
    return rec


def _patch_gemini_client():
    """Observation only. (1) Count thinking tokens (billed as output) that rlms' Gemini client
    omits, and copy every call into the active collector, so usage survives timeouts and child
    calls. (2) Record each call's prompt size, whether the run's question is in it, the response,
    finish reason, raw usage and any exception. Return values and exceptions pass through unchanged."""
    from rlm.clients import gemini as g
    if getattr(g.GeminiClient, "_route_pilot_patched", False):
        return
    orig_track, orig_completion, orig_acompletion = g.GeminiClient._track_cost, g.GeminiClient.completion, g.GeminiClient.acompletion

    def track(self, response, model):
        orig_track(self, response, model)
        u = getattr(response, "usage_metadata", None)
        tin = (getattr(u, "prompt_token_count", 0) or 0) if u else 0
        cand = (getattr(u, "candidates_token_count", 0) or 0) if u else 0
        th = (getattr(u, "thoughts_token_count", 0) or 0) if u else 0
        cached = (getattr(u, "cached_content_token_count", 0) or 0) if u else 0
        if th:
            self.model_output_tokens[model] += th
            self.model_total_tokens[model] += th
            self.last_completion_tokens += th
        with _LOCK:
            for c in _ACTIVE:
                c.add(model, tin, cand + th, cached=cached)
        rec = _CUR.get()
        if rec is not None:
            try:
                c0 = (getattr(response, "candidates", None) or [None])[0]
                fr = getattr(c0, "finish_reason", None) if c0 is not None else None
                pf = getattr(response, "prompt_feedback", None)
                rec.update(finish_reason=str(getattr(fr, "name", fr)) if fr is not None else None,
                           block_reason=str(getattr(pf, "block_reason", None)) if pf is not None else None,
                           usage={"prompt": tin, "candidates": cand, "thoughts": th,
                                  "cached": (getattr(u, "cached_content_token_count", 0) or 0) if u else 0})
            except Exception as e:                      # instrumentation must never break a run
                rec["instrumentation_error"] = repr(e)

    def _finish(rec, t, out=None, err=None):
        rec["latency_s"] = round(time.perf_counter() - t, 2)
        if err is not None:
            rec["error"] = f"{type(err).__name__}: {err}"
        else:
            rec["response_chars"] = len(out or "")
            rec["response"] = (out or "")[:RESPONSE_KEEP["value"]]

    def completion(self, prompt, model=None):
        rec, t = _new_record(self, prompt, model), time.perf_counter()
        token = _CUR.set(rec)
        try:
            out = orig_completion(self, prompt, model)
        except Exception as e:
            _finish(rec, t, err=e); raise
        finally:
            _CUR.reset(token)
        _finish(rec, t, out); return out

    async def acompletion(self, prompt, model=None):
        rec, t = _new_record(self, prompt, model), time.perf_counter()
        token = _CUR.set(rec)
        try:
            out = await orig_acompletion(self, prompt, model)
        except Exception as e:
            _finish(rec, t, err=e); raise
        finally:
            _CUR.reset(token)
        _finish(rec, t, out); return out

    g.GeminiClient._track_cost = track
    g.GeminiClient.completion = completion
    g.GeminiClient.acompletion = acompletion
    g.GeminiClient._route_pilot_patched = True


class _observe:
    """Context for one RLM / λ-RLM run: usage collector, call records, question."""
    def __init__(self, question):
        self.usage, self.calls, self.question = llm.Usage(), [], question

    def __enter__(self):
        with _LOCK:
            _ACTIVE.append(self.usage); _CALLS.append(self.calls)
        _QUESTION["text"] = self.question
        return self

    def __exit__(self, *exc):
        with _LOCK:
            _ACTIVE.remove(self.usage); _CALLS.remove(self.calls)
        _QUESTION["text"] = None
        return False


def run_rlm(inst, cfg):
    from rlm import RLM
    from rlm.logger import RLMLogger
    _patch_gemini_client()
    t0 = time.perf_counter()
    logger = RLMLogger()
    key = llm.api_key()
    RESPONSE_KEEP["value"] = 2000
    with _observe(inst["question"]) as ob:
        try:
            r = RLM(backend="gemini", backend_kwargs={"model_name": cfg["strong"], "api_key": key},
                    other_backends=["gemini"], other_backend_kwargs=[{"model_name": cfg["cheap"], "api_key": key}],
                    environment=cfg["rlm_env"], max_depth=1, max_iterations=cfg["rlm_max_iter"],
                    max_timeout=cfg["timeout_s"], max_tokens=cfg["rlm_max_tokens"], logger=logger)
            res = r.completion(inst["context"], root_prompt=inst["question"])
            return _result(str(res.response), ob.usage, t0, iterations=logger.iteration_count,
                           trace={"iterations": _rlm_trace(logger), "calls": ob.calls})
        except Exception as e:
            partial = getattr(e, "partial_answer", None) or ""
            return _result(partial, ob.usage, t0, "limit" if partial or "Exceeded" in type(e).__name__ else "failed",
                           f"{type(e).__name__}: {e}", iterations=logger.iteration_count,
                           trace={"iterations": _rlm_trace(logger), "calls": ob.calls})


def _rlm_trace(logger):
    try:
        traj = logger.get_trajectory() or {}
        out = []
        for it in traj.get("iterations", []):
            out.append({"response": str(it.get("response", ""))[:4000],
                        "code": [str(b.get("code", ""))[:3000] for b in it.get("code_blocks", [])],
                        "stdout": [str((b.get("result") or {}).get("stdout", ""))[:2000] for b in it.get("code_blocks", [])]})
        return out
    except Exception as e:
        return [{"trace_error": repr(e)}]


LAMBDA = None
LAMBDA_FILE = ROOT / "third_party" / "lambda_rlm.py"
LAMBDA_SHA = (ROOT / "third_party" / "lambda_rlm.sha256").read_text().split()[0]
# Invocation copied from the λ-RLM repository's benchmarks/benchmark.py (fetched 25 November 2026):
#   prompt = f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"   (_build_prompt)
#   LambdaRLM(backend=..., backend_kwargs=..., context_window_chars=100_000, verbose=False).completion(prompt)
# No `query` argument is passed there; λ-RLM extracts the question from the prompt itself.
LAMBDA_CONTEXT_WINDOW = 100_000


def run_lambda_rlm(inst, cfg):
    global LAMBDA
    _patch_gemini_client()
    t0 = time.perf_counter()
    sha = hashlib.sha256(LAMBDA_FILE.read_bytes()).hexdigest()
    if sha != LAMBDA_SHA:
        return _result("", llm.Usage(), t0, "failed", f"third_party/lambda_rlm.py was modified (sha256 {sha[:12]})")
    if LAMBDA is None:
        LAMBDA = _load("lambda_rlm_third_party", LAMBDA_FILE)
    RESPONSE_KEEP["value"] = 1_000_000                      # keep λ-RLM responses whole
    prompt = f"Context:\n{inst['context']}\n\nQuestion: {inst['question']}\n\nAnswer:"
    obs = {"invocation": {"prompt_format": "Context:\\n{context}\\n\\nQuestion: {question}\\n\\nAnswer:",
                          "context_window_chars": LAMBDA_CONTEXT_WINDOW, "query_argument": None, "backend": "gemini",
                          "model": cfg["strong"], "lambda_rlm_sha256": sha[:16], "prompt_chars": len(prompt)}}
    with _observe(inst["question"]) as ob:
        error = None
        try:
            lr = LAMBDA.LambdaRLM(backend="gemini", backend_kwargs={"model_name": cfg["strong"], "api_key": llm.api_key()},
                                  context_window_chars=LAMBDA_CONTEXT_WINDOW, verbose=False)
            # observers: call the original bound methods and record their inputs and outputs, nothing else
            o_parse, o_plan, o_build = lr._parse_task_type, lr._plan, lr._build_phi_code

            def parse_obs(response):
                t = o_parse(response); obs["detection_raw"] = response; obs["task_type"] = t.value; return t

            def plan_obs(task_type, n):
                pl = o_plan(task_type, n)
                obs["plan"] = {"task_type": pl.task_type.value, "compose_op": pl.compose_op.value, "use_filter": pl.pipeline.use_filter,
                               "k_star": pl.k_star, "tau_star": pl.tau_star, "depth": pl.depth, "n_chars": pl.n}
                return pl

            def build_obs(plan, query=""):
                code = o_build(plan, query); obs["query_passed_to_leaves"] = query; obs["phi_code_chars"] = len(code); return code

            lr._parse_task_type, lr._plan, lr._build_phi_code = parse_obs, plan_obs, build_obs
            res = lr.completion(prompt)
            answer = str(res.response)
        except Exception as e:
            answer, error = "", f"{type(e).__name__}: {e}"
    obs["diagnosis"] = _lambda_diagnosis(obs, ob.calls, inst["question"], answer, error)
    return _result(answer, ob.usage, t0, "failed" if error else "ok", error, lambda_rlm=obs,
                   trace={"lambda_rlm": obs, "calls": ob.calls})


def _lambda_diagnosis(obs, calls, question, answer, error):
    detect = [c for c in calls if "Single digit:" in c.get("prompt_tail", "")]
    answering = [c for c in calls if c not in detect]
    extracted = obs.get("query_passed_to_leaves")
    d = {"n_calls": len(calls), "n_detection_calls": len(detect), "n_answering_calls": len(answering),
         "task_type": obs.get("task_type"), "detection_raw": obs.get("detection_raw"),
         "question_extracted_by_lambda": extracted is not None and extracted.strip() == question.strip(),
         "question_in_answering_prompts": [c.get("contains_question") for c in answering],
         "answering_prompt_chars": [c.get("prompt_chars") for c in answering],
         "finish_reasons": [c.get("finish_reason") for c in calls],
         "api_errors": [c["error"] for c in calls if c.get("error")],
         "empty_responses": sum(1 for c in answering if not c.get("response_chars")),
         "n_pairs_parsed": len(scorer.parse_pairs(answer or ""))}
    if d["api_errors"]:
        cat = "api_failure"
    elif error:
        cat = "integration_or_execution_error"
    elif not d["question_extracted_by_lambda"]:
        cat = "integration: λ-RLM did not extract the question from the prompt"
    elif answering and not any(d["question_in_answering_prompts"]):
        cat = f"method: task type '{d['task_type']}' builds answering prompts without the question"
    elif answering and d["empty_responses"] == len(answering):
        cat = "model: empty responses"
    elif d["n_pairs_parsed"] == 0:
        cat = "model: answered without any user-ID pairs"
    else:
        cat = "answered with pairs"
    d["category"] = cat
    return d


# ------------------------------------------------------------------------------ ours
def run_ours(inst, cfg, verify_frac: float):
    """InterpretQuery live; cheap classification from the cached real pass (charged at its logged
    tokens and latency, per query); verification live with the strong model; aggregation and
    pair construction deterministic."""
    with llm.recording() as calls:
        res = _run_ours(inst, cfg, verify_frac)
    res.setdefault("trace", {})
    if isinstance(res["trace"], list):
        res["trace"] = {"steps": res["trace"]}
    res["trace"]["calls"] = calls
    return res


def _run_ours(inst, cfg, verify_frac):
    t0, usage = time.perf_counter(), llm.Usage()
    cached_latency = 0.0
    q, raw, err = interpret.interpret(inst["question"], cfg["strong"], usage)
    if q is None:
        return _result("", usage, t0, "failed", f"InterpretQuery failed: {err}", spec_raw=raw)
    recs, cache_rows = inst["records"], inst["cheap_rows"]
    n = len(recs)
    cheap_labels = [cache_rows[i]["label"] if cache_rows[i]["label"] in LABELS else FAIL for i in range(n)]
    cheap_conf = [cache_rows[i]["confidence"] if cheap_labels[i] != FAIL else 0.0 for i in range(n)]
    per_cheap = inst["cheap_pass_usd"] / n
    per_strong = inst["strong_pass_usd"] / n            # estimate used only for planning
    costs = Costs(per_cheap, per_strong)
    contract = Contract(inst["cheap_pass_usd"] + verify_frac * n * per_strong + 1e-6)   # +1e-6 USD: float slack
    strong_live = [FAIL] * n
    cache = {"cheap": (cheap_labels, cheap_conf), "strong": (strong_live, [0.99] * n)}
    ws = Workspace(q, [r.user for r in recs], [r.date for r in recs], [r.text for r in recs])
    charged_calls, trace, live_changes = set(), [], 0
    cached = llm.Usage()                               # tokens of the cached pass: charged, not paid again
    while True:
        cands, notes = generate_routes(ws, contract, costs)
        chosen, why = select(ws, cands, contract, costs)
        if chosen is None:
            trace.append({"stop": why})
            break
        if chosen.g == "ClassifyBatch":
            for i in chosen.sigma:                     # charge each cached API call once
                row = cache_rows[i]
                if row["call_id"] not in charged_calls:
                    charged_calls.add(row["call_id"])
                    usage.add(row["model"], row["batch_in_tok"], row["batch_out_tok"], row.get("attempts", 1))
                    cached.add(row["model"], row["batch_in_tok"], row["batch_out_tok"], row.get("attempts", 1))
                    cached_latency += row["batch_latency_s"]
        elif chosen.g == "VerifyRecords":
            chunk = [recs[i] for i in chosen.sigma]
            prompt = CLASSIFY.PROMPT.format(items="\n".join(f"{r.idx}: {r.text}" for r in chunk))
            rows = None
            for _ in range(3):
                text, _ = llm.generate(cfg["strong"], prompt, schema=CLASSIFY.GEMINI_SCHEMA, usage=usage)
                try:
                    rows = CLASSIFY.parse(text, chunk); break
                except Exception:
                    rows = None
            for k, i in enumerate(chosen.sigma):
                strong_live[i] = rows[k]["label"] if rows else FAIL
        effect = execute(ws, chosen, cache, costs)
        trace.append({"route": chosen.short(), "rule": chosen.rule, "candidates": [c.short() for c in cands], "effect": effect})
    if ws.pairs is None:
        return _result("", usage, t0, "failed", status(ws), trace=trace)
    answer = "\n".join(f"({a}, {b})" for a, b in sorted(ws.pairs))
    live_latency = time.perf_counter() - t0
    res = _result(answer, usage, t0, spec=interpret.canonical(q).__repr__(), trace=trace,
                  verified=len(ws.verified), steps=ws.steps)
    # wall-clock = live part (interpretation + verification) + the measured latency of the cached
    # cheap pass, summed as if its batches ran one after another
    res["latency_s"] = round(live_latency + cached_latency, 2)
    res["usd_new"] = round(usage.usd - cached.usd, 6)      # money actually spent by this run
    res["latency_live_s"] = round(live_latency, 2)
    res["latency_cached_classification_s"] = round(cached_latency, 2)
    return res


SYSTEMS = {
    "direct": run_direct,
    "codeact": run_codeact,                 # retired: text-block interface (kept for reproducibility)
    "codeact_gemini": run_codeact_gemini,
    "rlm": run_rlm,
    "lambda_rlm": run_lambda_rlm,
    "ours_10": lambda inst, cfg: run_ours(inst, cfg, 0.10),
    "ours_full": lambda inst, cfg: run_ours(inst, cfg, 1.00),
}
