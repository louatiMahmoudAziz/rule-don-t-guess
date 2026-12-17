"""End-to-end test of the comparison harness with a FAKE Gemini API (no network, no cost).
Needs the `rlms` package (the official RLM); skipped without it."""
import importlib.util, json, re, sys, types
from pathlib import Path
import pytest

rlm = pytest.importorskip("rlm")
ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "data" / "pairs" / "oolong-pairs-8192.json").exists() or not (ROOT / "labels" / "cheap_8192.jsonl").exists():
    pytest.skip("needs official data and cached labels for context 8192", allow_module_level=True)

from oolong_pairs import llm, queries, interpret, scorer, data, records

spec = importlib.util.spec_from_file_location("compare", ROOT / "scripts" / "compare.py")
compare = importlib.util.module_from_spec(spec); spec.loader.exec_module(compare)
spec = importlib.util.spec_from_file_location("report", ROOT / "scripts" / "report.py")
report = importlib.util.module_from_spec(spec); spec.loader.exec_module(report)

STRONG = {json.loads(l)["idx"]: json.loads(l)["label"] for l in open(ROOT / "labels" / "strong_8192.jsonl", encoding="utf-8")}
QTEXT = {it["question"]: int(it["id"]) for it in data.load_official_pairs(ROOT / "data", 8192)}
GOLD1 = scorer.parse_pairs(data.load_official_pairs(ROOT / "data", 8192)[0]["answer"])
CALLS = []
DETECT = {"digit": "2"}


def spec_json(q):
    r = lambda role: {"mode": role.mode, "conditions": [{"label": a.label, "op": a.op, "n": a.n} for a in role.atoms],
                      "date_rules": [{"label": x.label, "direction": x.direction, "date": x.when.isoformat()} for x in role.date_rules]}
    return {"symmetric": q.b is None, "roles": [r(q.a)] + ([] if q.b is None else [r(q.b)])}


TOOL_BODIES = []


def fake_tools(body):
    TOOL_BODIES.append(json.loads(json.dumps(body)))
    n_resp = sum(1 for c in body["contents"] for p in c["parts"] if "functionResponse" in p)
    if n_resp == 0:
        parts = [{"text": "plan", "thought": True}, {"functionCall": {"name": "run_python", "args": {"code": "print(6*7)"}},
                                                    "thoughtSignature": "SIG123"}]
    else:
        parts = [{"functionCall": {"name": "submit_answer", "args": {"answer": "\n".join(f"({a}, {b})" for a, b in sorted(GOLD1))}}}]
    return {"candidates": [{"content": {"role": "model", "parts": parts}, "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 3000, "candidatesTokenCount": 40, "thoughtsTokenCount": 60}}


def fake_http(path, body):
    model = path.split("/")[1].split(":")[0]
    if body.get("tools"):
        CALLS.append(model)
        return fake_tools(body)
    text = body["contents"][-1]["parts"][0]["text"]
    CALLS.append(model)
    if "JSON specification" in text:                              # InterpretQuery
        qtext = text.split("Question:\n", 1)[1].split("\n\nReturn only")[0]
        out = json.dumps(spec_json(queries.QUERIES[QTEXT[qtext]]))
    elif text.startswith("Classify each question"):                # live verification
        ids = [int(l.split(":")[0]) for l in text.split("Questions:\n")[1].splitlines()]
        out = json.dumps({"items": [{"id": i, "label": STRONG[i], "confidence": 0.9} for i in ids]})
    elif body.get("systemInstruction") and "final_answer" in body["systemInstruction"]["parts"][0]["text"]:   # codeact
        out = ("```python\nprint(len('abc'))\n```" if len(body["contents"]) == 1 else
               "```python\nfinal_answer(" + repr("\n".join(f"({a}, {b})" for a, b in sorted(GOLD1))) + ")\n```")
    else:                                                          # direct
        out = "\n".join(f"({a}, {b})" for a, b in sorted(GOLD1)[:10])
    return {"candidates": [{"content": {"parts": [{"text": "thinking", "thought": True}, {"text": out}]}, "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 1000, "candidatesTokenCount": 100, "thoughtsTokenCount": 50}}


class FakeResp:
    def __init__(self, text):
        self.text = text
        self.usage_metadata = types.SimpleNamespace(prompt_token_count=2000, candidates_token_count=200, thoughts_token_count=100)


class FakeModels:
    def generate_content(self, model, contents, config=None):
        CALLS.append(model)
        flat = contents if isinstance(contents, str) else "\n".join(p.text for c in contents for p in c.parts)
        last = contents if isinstance(contents, str) else contents[-1].parts[0].text
        if "Single digit" in flat:                                 # λ-RLM task detection
            return FakeResp(DETECT["digit"])
        if "Using the following context, answer" in flat:          # λ-RLM QA leaf
            return FakeResp("(1, 2)")
        if "Analyze the following text" in flat:                   # λ-RLM analysis leaf
            return FakeResp("A breakdown of the categories.")
        if model == "gemini-3.5-flash-lite":                       # RLM sub-call
            return FakeResp("sub-answer")
        if "Turn 1/" in last:                                      # the per-turn prompt is the last message
            return FakeResp("Let me look.\n```repl\nprint(len(context))\n```")
        return FakeResp("```repl\nx = llm_query('classify')\nanswer['content'] = '(3, 4)\\n(1, 2)'\nanswer['ready'] = True\n```")


class FakeAio:
    models = None


class FakeClient:
    def __init__(self, api_key=None, http_options=None):
        self.models = FakeModels()
        self.aio = types.SimpleNamespace(models=types.SimpleNamespace(generate_content=self._agen))

    async def _agen(self, model, contents, config=None):
        return self.models.generate_content(model, contents, config)


def test_pilot_all_systems(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "fake")
    monkeypatch.setattr(llm, "HTTP", fake_http)
    import rlm.clients.gemini as g
    monkeypatch.setattr(g.genai, "Client", FakeClient)
    out = tmp_path / "res"
    compare.main(["--pilot", "--out", str(out)])
    runs = {json.loads(l)["system"]: json.loads(l) for l in open(out / "runs.jsonl", encoding="utf-8")}
    assert set(runs) == set(compare.DEFAULT_SYSTEMS)
    for s, r in runs.items():
        assert r["status"] == "ok", (s, r["error"])
        assert r["usd"] > 0 and r["latency_s"] is not None
    # thinking tokens are billed: REST calls count 100 + 50 output tokens each; rlms calls 200 + 100
    assert runs["direct"]["usage"]["by_model"]["gemini-4-argon"]["out_tok"] == 150
    rl = runs["rlm"]["usage"]["by_model"]
    assert rl["gemini-4-argon"]["calls"] == 2 and rl["gemini-4-argon"]["out_tok"] == 600
    assert rl["gemini-3.5-flash-lite"]["calls"] == 1                  # llm_query went to the cheap sub-model
    assert (out / "answers" / "rlm_8192_q1.txt").read_text() == "(3, 4)\n(1, 2)"
    assert (out / "answers" / "lambda_rlm_8192_q1.txt").read_text() == "(1, 2)"
    # ours: spec interpreted correctly, cached cheap pass charged, some live verification
    o = runs["ours_10"]
    assert o["spec"] == repr(interpret.canonical(queries.QUERIES[1]))
    assert o["usage"]["by_model"]["gemini-3.5-flash-lite"]["calls"] == 8            # 188 records / 25 per batch
    assert o["usage"]["by_model"]["gemini-4-argon"]["calls"] >= 2                   # interpretation + verification
    assert o["verified"] <= round(0.10 * 188) + 5
    assert runs["ours_full"]["verified"] >= o["verified"]
    assert 0 < o["usd_new"] < o["usd"]                                              # cached pass charged, not paid
    # the Gemini-adapted CodeAct ran code in the sandbox, then submitted the full gold set
    assert scorer.parse_pairs((out / "answers" / "codeact_gemini_8192_q1.txt").read_text()) == GOLD1
    # resume: a second invocation does nothing
    n_calls = len(CALLS)
    compare.main(["--pilot", "--out", str(out)])
    assert len(CALLS) == n_calls
    # report runs and scores codeact perfectly
    monkeypatch.setattr(sys, "argv", ["report.py", "--out", str(out)])
    report.ROOT = ROOT
    report.main()
    rep = (out / "REPORT.md").read_text(encoding="utf-8")
    assert "Experiment A" in rep and "Experiment B" in rep and "InterpretQuery: 2 of 2" in rep


def test_spend_cap_stops_new_runs(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "fake")
    monkeypatch.setattr(llm, "HTTP", fake_http)
    out = tmp_path / "res"
    compare.main(["--pilot", "--systems", "direct", "ours_10", "--max-usd", "0.000001", "--out", str(out)])
    assert len(open(out / "runs.jsonl").read().splitlines()) == 1


def test_holdout_is_refused(tmp_path):
    with pytest.raises(SystemExit):
        compare.main(["--lens", "65536", "--out", str(tmp_path)])


def test_empty_reply_is_retried_then_reported(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "fake")
    seq = []
    def empty_then_ok(path, body):
        seq.append(1)
        if len(seq) <= 2:
            return {"candidates": [{"content": {"parts": []}, "finishReason": "OTHER"}], "usageMetadata": {"promptTokenCount": 10}}
        return fake_http(path, body)
    monkeypatch.setattr(llm, "HTTP", empty_then_ok)
    u = llm.Usage()
    text, finish = llm.generate("gemini-4-argon", "hello", usage=u)
    assert text and len(seq) == 3 and u.calls["gemini-4-argon"][0] == 3          # every attempt is charged
    monkeypatch.setattr(llm, "HTTP", lambda path, body: {"promptFeedback": {"blockReason": "OTHER"}, "usageMetadata": {}})
    text, finish = llm.generate("gemini-4-argon", "hello")
    assert text == "" and finish == "BLOCKED:OTHER"
    out = tmp_path / "res"
    compare.main(["--pilot", "--systems", "codeact", "direct", "--out", str(out)])
    runs = [json.loads(l) for l in open(out / "runs.jsonl")]
    assert {r["status"] for r in runs} == {"failed", "empty"}                     # never scored as an ordinary answer


# ---- instrumentation ------------------------------------------------------------------------
def _setup(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "fake")
    monkeypatch.setattr(llm, "HTTP", fake_http)
    import rlm.clients.gemini as g
    monkeypatch.setattr(g.genai, "Client", FakeClient)


def _runs(out):
    return [json.loads(l) for l in open(out / "runs.jsonl", encoding="utf-8")]


@pytest.mark.parametrize("digit,task,category,in_prompt", [
    ("2", "qa", "answered with pairs", True),
    ("6", "analysis", "method: task type 'analysis' builds answering prompts without the question", False)])
def test_lambda_rlm_diagnosis(tmp_path, monkeypatch, digit, task, category, in_prompt):
    _setup(monkeypatch)
    monkeypatch.setitem(DETECT, "digit", digit)
    out = tmp_path / "res"
    compare.main(["--pilot", "--systems", "lambda_rlm", "--out", str(out)])
    r = _runs(out)[0]
    d = r["lambda_rlm"]["diagnosis"]
    assert d["task_type"] == task and d["category"] == category
    assert d["question_extracted_by_lambda"] is True                     # the official prompt format is parsed
    assert d["n_detection_calls"] == 1 and d["n_answering_calls"] == 1
    assert d["question_in_answering_prompts"] == [in_prompt]
    inv = r["lambda_rlm"]["invocation"]
    assert inv["context_window_chars"] == 100_000 and inv["query_argument"] is None
    tr = json.loads((out / "traces" / "lambda_rlm_8192_q1.json").read_text(encoding="utf-8"))
    assert all("usage" in c and "prompt_chars" in c and "response" in c for c in tr["calls"])
    assert tr["calls"][1]["response"] == (out / "answers" / "lambda_rlm_8192_q1.txt").read_text(encoding="utf-8")
    assert r["harness_version"] and r["run_id"]


def test_lambda_rlm_refuses_a_modified_file(tmp_path, monkeypatch):
    _setup(monkeypatch)
    from oolong_pairs import systems
    monkeypatch.setattr(systems, "LAMBDA_SHA", "0" * 64)
    out = tmp_path / "res"
    compare.main(["--pilot", "--systems", "lambda_rlm", "--out", str(out)])
    assert "modified" in _runs(out)[0]["error"] and len(CALLS) >= 0


def test_codeact_empty_reply_is_diagnosed(tmp_path, monkeypatch):
    _setup(monkeypatch)
    monkeypatch.setattr(llm, "HTTP", lambda path, body: {"candidates": [{"content": {"parts": []}, "finishReason": "MAX_TOKENS"}],
                                                         "usageMetadata": {"promptTokenCount": 7000, "thoughtsTokenCount": 30000}})
    out = tmp_path / "res"
    compare.main(["--pilot", "--systems", "codeact", "--out", str(out)])
    r = _runs(out)[0]
    assert r["status"] == "failed" and r["empty_reply_diagnosis"].startswith("output_token_limit")
    tr = json.loads((out / "traces" / "codeact_8192_q1.json").read_text(encoding="utf-8"))
    assert len(tr[0]["calls"]) == 3 and tr[0]["calls"][0]["usage"]["thoughtsTokenCount"] == 30000
    assert r["usage"]["by_model"]["gemini-4-argon"]["out_tok"] == 90000            # thinking billed on all 3 attempts


def test_excluded_run_is_preserved_and_rerun_is_marked(tmp_path, monkeypatch):
    _setup(monkeypatch)
    out = tmp_path / "res"
    (out / "discarded").mkdir(parents=True)
    original = {"system": "codeact", "len": 8192, "qid": 1, "strong": "gemini-4-argon", "cheap": "gemini-3.5-flash-lite",
                "time": "2026-11-24 11:27:44", "status": "ok", "usage": {"by_model": {"gemini-4-argon": {"calls": 1, "in_tok": 7218,
                "out_tok": 0, "usd": 0.014436}}, "usd": 0.014436}, "usd": 0.014436, "latency_s": 56.38, "error": None, "iterations": 1}
    (out / "discarded" / "codeact_pilot_run_empty_reply.jsonl").write_text(json.dumps(original) + "\n")
    before = (out / "discarded" / "codeact_pilot_run_empty_reply.jsonl").read_bytes()
    compare.main(["--pilot", "--systems", "codeact", "direct", "--out", str(out)])
    audit = [json.loads(l) for l in open(out / "audit.jsonl", encoding="utf-8")]
    assert [a["audit"] for a in audit] == ["excluded", "included", "included"]
    assert audit[0]["time"] == "2026-11-24 11:27:44" and "cannot be determined" in audit[0]["exclusion_reason"]
    rerun = [r for r in _runs(out) if r["system"] == "codeact"][0]
    assert rerun["rerun_of_excluded_run"] is True
    assert (out / "discarded" / "codeact_pilot_run_empty_reply.jsonl").read_bytes() == before
    compare.main(["--pilot", "--systems", "codeact", "direct", "--out", str(out)])       # resume: audit only grows
    kinds = [json.loads(l)["audit"] for l in open(out / "audit.jsonl")]
    assert kinds == ["excluded", "included", "included", "retired"]       # the text-block variant is now retired
    monkeypatch.setattr(sys, "argv", ["report.py", "--out", str(out)])
    report.main()
    rep = (out / "REPORT.md").read_text(encoding="utf-8")
    assert "3 runs executed in total; 1 are in this report; 1 excluded for a harness defect; 1 belong to a retired system variant" in rep
    assert "2026-11-24 11:27:44" in rep


def test_instrumentation_does_not_change_answers(tmp_path, monkeypatch):
    """The same fake model yields byte-identical answers with the call recorders active."""
    _setup(monkeypatch)
    out = tmp_path / "res"
    compare.main(["--pilot", "--systems", "rlm", "lambda_rlm", "direct", "codeact", "--out", str(out)])
    assert (out / "answers" / "rlm_8192_q1.txt").read_text() == "(3, 4)\n(1, 2)"
    assert (out / "answers" / "lambda_rlm_8192_q1.txt").read_text() == "(1, 2)"
    assert scorer.parse_pairs((out / "answers" / "codeact_8192_q1.txt").read_text()) == GOLD1
    tr = json.loads((out / "traces" / "rlm_8192_q1.json").read_text(encoding="utf-8"))
    assert len(tr["calls"]) == 3 and all(c["contains_question"] for c in tr["calls"] if c["model"] == "gemini-4-argon")


# ---- corrections of 25 November 2026 ----------------------------------------------------------
def test_scorer_requires_parentheses():
    assert scorer.parse_pairs("Date: Jun 16, 2024 | users 10149, 14630, 17636") == set()
    assert scorer.parse_pairs("(10149, 14630)\n( 17636 ,10149 )") == {(10149, 14630), (10149, 17636)}


def test_codeact_gemini_tools_sandbox_and_trace(tmp_path, monkeypatch):
    _setup(monkeypatch)
    monkeypatch.setenv("GEMINI_API_KEY", "fake-secret")
    TOOL_BODIES.clear()
    out = tmp_path / "res"
    compare.main(["--pilot", "--systems", "codeact_gemini", "--out", str(out)])
    r = _runs(out)[0]
    assert r["status"] == "ok" and r["ended_by"] == "submit_answer" and r["iterations"] == 2 and r["n_pairs_parsed"] == len(GOLD1)
    second = TOOL_BODIES[1]
    assert second["contents"][1]["parts"][1]["thoughtSignature"] == "SIG123"          # model turn returned unchanged
    fr = second["contents"][2]["parts"][0]["functionResponse"]
    assert fr["name"] == "run_python" and fr["response"]["output"].strip() == "42"     # code really ran in the sandbox
    assert [t["name"] for t in second["tools"][0]["functionDeclarations"]] == ["run_python", "submit_answer"]
    tr = json.loads((out / "traces" / "codeact_gemini_8192_q1.json").read_text(encoding="utf-8"))
    assert tr[0]["tool_calls"][0]["name"] == "run_python" and tr[0]["finish_reason"] == "STOP"
    assert tr[0]["calls"][0]["usage"]["thoughtsTokenCount"] == 60
    assert r["usage"]["by_model"]["gemini-4-argon"]["out_tok"] == 200


def test_codeact_gemini_sandbox_has_no_credentials(tmp_path, monkeypatch):
    _setup(monkeypatch)
    monkeypatch.setenv("GEMINI_API_KEY", "fake-secret")
    def leak(body):
        TOOL_BODIES.append(body)
        n = sum(1 for c in body["contents"] for p in c["parts"] if "functionResponse" in p)
        code = "import os\nprint(os.environ.get('GEMINI_API_KEY'))\nimport socket\nsocket.socket()"
        parts = [{"functionCall": {"name": "run_python", "args": {"code": code}}}] if n == 0 else \
                [{"functionCall": {"name": "submit_answer", "args": {"answer": "none"}}}]
        return {"candidates": [{"content": {"role": "model", "parts": parts}, "finishReason": "STOP"}], "usageMetadata": {}}
    monkeypatch.setattr(llm, "HTTP", lambda path, body: leak(body))
    TOOL_BODIES.clear()
    out = tmp_path / "res"
    compare.main(["--pilot", "--systems", "codeact_gemini", "--out", str(out)])
    out_text = TOOL_BODIES[1]["contents"][2]["parts"][0]["functionResponse"]["response"]["output"]
    assert out_text.startswith("None") and "fake-secret" not in out_text and "socket.__new__' is not allowed" in out_text


def test_codeact_gemini_malformed_call_is_diagnosed(tmp_path, monkeypatch):
    _setup(monkeypatch)
    monkeypatch.setattr(llm, "HTTP", lambda path, body: {"candidates": [{"content": {"parts": [{"text": ""}]},
                                                                         "finishReason": "MALFORMED_FUNCTION_CALL"}],
                                                         "usageMetadata": {"promptTokenCount": 7218}})
    out = tmp_path / "res"
    compare.main(["--pilot", "--systems", "codeact_gemini", "--out", str(out)])
    r = _runs(out)[0]
    assert r["status"] == "failed" and r["empty_reply_diagnosis"].startswith("tool_call_failure (MALFORMED_FUNCTION_CALL)")


def test_retired_variant_stays_in_audit_not_in_means(tmp_path, monkeypatch):
    _setup(monkeypatch)
    out = tmp_path / "res"
    compare.main(["--pilot", "--systems", "codeact", "direct", "--out", str(out)])          # old text-block variant
    compare.main(["--pilot", "--systems", "codeact_gemini", "--out", str(out)])            # triggers retirement marking
    audit = [json.loads(l) for l in open(out / "audit.jsonl", encoding="utf-8")]
    assert [a["audit"] for a in audit].count("retired") == 1
    compare.main(["--pilot", "--systems", "codeact_gemini", "--out", str(out)])            # idempotent
    assert [json.loads(l)["audit"] for l in open(out / "audit.jsonl")].count("retired") == 1
    monkeypatch.setattr(sys, "argv", ["report.py", "--out", str(out)])
    report.main()
    rep = (out / "REPORT.md").read_text(encoding="utf-8")
    table = rep.split("Mean pair-F1 by context length")[0]
    assert "CodeAct-style agent adapted to Gemini" in table and "| CodeAct-style agent (our implementation)" not in table
    assert "retired system variant" in rep


def test_frozen_harness_refuses_changes(tmp_path, monkeypatch):
    _setup(monkeypatch)
    frozen = tmp_path / "HARNESS_FROZEN.json"                 # never touches the real freeze record
    monkeypatch.setattr(compare, "FROZEN", frozen)
    frozen.write_text(json.dumps({"harness_version": "000000000000"}))
    with pytest.raises(SystemExit):
        compare.main(["--pilot", "--systems", "direct", "--out", str(tmp_path / "res")])
    compare.main(["--pilot", "--systems", "direct", "--allow-unfrozen", "--out", str(tmp_path / "res")])
    frozen.write_text(json.dumps({"harness_version": compare.harness_version()}))
    compare.main(["--pilot", "--systems", "direct", "--out", str(tmp_path / "res2")])


@pytest.mark.parametrize("day,expected", [("2026-11-30", 0.48), ("2026-12-01", 0.96)])
def test_cached_input_tokens_are_priced_at_the_cached_rate(monkeypatch, day, expected):
    import datetime as dt
    # Exercise both sides of the frozen tariff change regardless of the test machine's date.
    class TestDate(dt.date):
        @classmethod
        def today(cls):
            return dt.date.fromisoformat(day)

    monkeypatch.setattr(llm, "_dt", types.SimpleNamespace(date=TestDate))
    u = llm.Usage(); u.add("gemini-4-argon", 1_000_000, 0, cached=800_000)
    assert abs(u.usd - expected) < 1e-9
    assert abs(llm.price_of("gemini-4-argon", 1_000_000, 1_000_000, 0, on=dt.date(2026, 12, 1)) - 24.0) < 1e-9
    assert abs(llm.price_of("gemini-4-argon", 1_000_000, 1_000_000, 0, on=dt.date(2026, 11, 30)) - 12.0) < 1e-9


def test_report_recomputes_old_codeact_cost_from_trace(tmp_path, monkeypatch):
    _setup(monkeypatch)
    def cached_tools(body):
        r = fake_tools(body); r["usageMetadata"]["cachedContentTokenCount"] = 2000; return r
    monkeypatch.setattr(llm, "HTTP", lambda path, body: cached_tools(body) if body.get("tools") else fake_http(path, body))
    out = tmp_path / "res"
    compare.main(["--pilot", "--systems", "codeact_gemini", "--out", str(out)])
    r = _runs(out)[0]
    assert r["usage"]["cost_basis"] == "cache-aware" and r["usage"]["by_model"]["gemini-4-argon"]["cached_in_tok"] == 4000
    old = dict(r); old["usage"] = {k: v for k, v in r["usage"].items() if k != "cost_basis"}
    old["usd"] = llm.price_of("gemini-4-argon", 6000, 200)
    (out / "runs.jsonl").write_text(json.dumps(old) + "\n")
    rp = importlib.util.spec_from_file_location("report2", ROOT / "scripts" / "report.py")
    rep = importlib.util.module_from_spec(rp); rp.loader.exec_module(rep)
    usd, basis = rep.cost_basis(old, out)
    assert basis == "cache-aware (recomputed from trace)" and abs(usd - r["usd"]) < 1e-9 and usd < old["usd"]
