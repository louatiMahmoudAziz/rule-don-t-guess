"""Offline E3 and frozen tariff tests. No real model or execution of generated code."""

from dataclasses import replace
from io import StringIO
import json
import math
import os
from pathlib import Path
from statistics import linear_regression
import sys

import pytest

from e3 import calls
from e3.audit import audit, read_attempts
from e3 import __main__ as runner
from e3.calls import Calls, Config, Limit, accounting, preset
from e3.sandbox import Sandbox
from inference_cost import DEFAULT_COEFFICIENTS


def test_4b_extrapolation_and_published_rates():
    x = [math.log(n) for n in (8, 14, 32)]
    rates = []
    for observed, r2 in [
        ((0.06, 0.07, 0.14), 0.9429369950697428),
        ((0.06, 0.28, 0.57), 0.9008114138735718),
    ]:
        y = list(map(math.log, observed))
        b, intercept = linear_regression(x, y)
        residual = sum((yi - intercept - b * xi) ** 2 for xi, yi in zip(x, y))
        assert 1 - residual / sum((yi - sum(y) / 3) ** 2 for yi in y) == pytest.approx(r2)
        rates.append(round(1000 * math.exp(intercept) * 4**b))
    assert DEFAULT_COEFFICIENTS == {
        "Qwen3-4B": tuple(rates),
        "Qwen3-8B": (60, 60),
        "Qwen3-32B": (140, 570),
    }
    assert rates == [36, 26]
    with pytest.raises(TypeError):
        DEFAULT_COEFFICIENTS["Qwen3-4B"] = (1, 1)


def reply(text, finish="stop"):
    return 200, json.dumps(
        dict(
            choices=[dict(message=dict(content=text), finish_reason=finish)],
            usage=dict(
                prompt_tokens=10,
                completion_tokens=8,
                total_tokens=18,
                prompt_tokens_details=dict(cached_tokens=9),
                completion_tokens_details=dict(reasoning_tokens=4),
            ),
        )
    ).encode()


@pytest.fixture(autouse=True)
def api(monkeypatch):
    pending = []

    def fake(port, body, seconds):
        assert body["model"] == "Qwen3-32B" if port == 8100 else body["model"] == "Qwen3-4B"
        assert seconds > 0 and body["chat_template_kwargs"] == {"enable_thinking": False}
        return pending.pop(0)

    monkeypatch.setattr(calls, "post", fake)
    monkeypatch.setattr(calls.time, "sleep", lambda seconds: None)
    return pending


def test_retries_failures_thinking_cache_budgets_and_sensitivity(api):
    api.extend(
        [
            (503, b'{"usage":{"prompt_tokens":6,"completion_tokens":2}}'),
            reply("plan"),
            reply("answer"),
            (400, b'{"usage":{"prompt_tokens":3}}'),
        ]
    )
    trace = StringIO()
    ledger = Calls(Config(retries=1), trace)
    assert ledger.completion([]) == "plan"
    assert ledger.recursive("question") == "answer"
    with pytest.raises(RuntimeError, match="400"):
        ledger.recursive("failure")
    report = accounting(ledger.records)
    root = report["by_role"]["root"]
    assert root["call_count"] == 2 and root["input_tokens"]["total"] == 16
    assert root["normalized_cost"]["total"] == 16 * 140 + 10 * 570
    assert [c["parent"] for c in ledger.records] == [None, None, 2, 2]
    child = report["by_role"]["recursive"]
    assert child["normalized_cost"] == dict(known_sum=13 * 36 + 8 * 26, missing_attempts=1, total=None)
    assert report["total"]["call_count"] == 4
    assert (
        report["sensitivity_4b_output"]["36"]["known_sum"]
        == report["total"]["normalized_cost"]["known_sum"] + 80
    )
    assert report["sensitivity_4b_output"]["60"]["total"] is None
    events = [json.loads(line) for line in trace.getvalue().splitlines()]
    assert [e["event"] for e in events] == ["request", "response"] * 4
    assert events[0]["body"] == events[2]["body"] and events[2]["retry"] == 1


def test_limits_and_missing_counts(api):
    assert (preset("pilot").wall_seconds, preset("pilot").request_seconds) == (1200, 300)
    assert (preset("relaxed").wall_seconds, preset("relaxed").request_seconds) == (0, 900)
    for option in ("max_tokens", "max_cost"):
        ledger = Calls(replace(Config(), **{option: 1}), StringIO())
        with pytest.raises(Limit):
            ledger.completion([])
        assert not ledger.records
    ledger = Calls(Config(max_calls=1), StringIO())
    api.append((200, b"bad json"))
    with pytest.raises(RuntimeError):
        ledger.completion([])
    assert ledger.records[0]["missing_usage"] and ledger.tokens == 32768
    with pytest.raises(Limit):
        ledger.recursive("not sent")
    ledger = Calls(Config(wall_seconds=1), StringIO())
    ledger.start -= 2
    with pytest.raises(Limit):
        ledger.completion([])


def test_truncation_is_charged_and_never_executed(api):
    api.append(reply("partial", finish="length"))
    ledger = Calls(Config(), StringIO())
    with pytest.raises(RuntimeError, match="Unfinished"):
        ledger.completion([])
    assert ledger.records[0]["normalized_cost"] == 5960


class FakeREPL(Sandbox):
    """Only emulate RPC results. No source text evaluation on the test host."""

    def __enter__(self):
        self.partial = "(88, 99)"
        return self

    def __exit__(self, *args):
        pass

    def exchange(self, **request):
        if "variable" in request:
            assert request["variable"] == "pairs"
            return dict(final="(1, 2)", stderr="")
        assert request["code"] == "lookup()"
        self.calls.recursive("chunk 1")
        self.calls.recursive("chunk 2")
        return dict(stdout="x" * 23000 + "END", stderr="", variables=["pairs"], final=None)


@pytest.mark.parametrize("variant", ["pilot", "relaxed", "paper-adapted"])
def test_official_controller_and_both_levels(api, variant):
    pytest.importorskip("rlm")
    from e3.controller import run_query

    trace = StringIO()
    api.extend(
        [
            reply("```repl\nlookup()\n```"),
            reply("a"),
            reply("b"),
            reply("FINAL_VAR(pairs)" if variant == "paper-adapted" else "No answer"),
        ]
    )
    if variant != "paper-adapted":
        api.append(reply("(1, 2)"))
    result, records = run_query(
        replace(preset(variant), iterations=2), "hidden-context", "QUESTION", trace, environment=FakeREPL
    )
    assert result["answer"] == "(1, 2)", result["error"]
    assert result["method"] == ("FINAL_VAR" if variant == "paper-adapted" else "iteration_fallback")
    assert len(records) == (4 if variant == "paper-adapted" else 5)
    assert [r["role"] for r in records[:4]] == ["root", "recursive", "recursive", "root"]
    requests = [
        row for row in map(json.loads, trace.getvalue().splitlines()) if row["event"] == "request"
    ]
    assert "hidden-context" not in str(requests[0]) and "QUESTION" in str(requests[0])
    if variant != "paper-adapted":
        assert "orchestrator" in str(requests[0])
    assert "END" not in str(requests[3]) and "20000" not in str(requests[3])


def test_package_accepts_ready_answer_after_recursive_calls(api):
    pytest.importorskip("rlm")
    from e3.controller import run_query

    class Ready(FakeREPL):
        def exchange(self, **request):
            return dict(super().exchange(**request), final="(1, 2)")

    api.extend([reply("```repl\nlookup()\n```"), reply("a"), reply("b")])
    result, records = run_query(Config(), "data", "question", StringIO(), environment=Ready)
    assert result["method"] == "answer" and result["answer"] == "(1, 2)"
    assert result["usage"]["total"]["normalized_cost"]["total"] == 5960 + 2 * (360 + 8 * 26)
    assert len(records) == 3


def test_saved_output_is_complete_despite_history_clipping(monkeypatch):
    trace = StringIO()
    env = Sandbox(Calls(Config(), trace), "data")
    message = "y" * 33000 + "END"
    monkeypatch.setattr(env, "write", lambda obj: None)
    monkeypatch.setattr(
        env,
        "read",
        lambda: dict(op="result", stdout=message, stderr="", variables=[], final=None, partial=""),
    )
    env.exchange(code=message)
    assert list(map(json.loads, trace.getvalue().splitlines()))[1]["result"]["stdout"] == message
    assert trace.getvalue().count(message) == 2


def test_unsubmitted_content_never_becomes_prediction(api):
    pytest.importorskip("rlm")
    from e3.controller import run_query

    api.append(reply("unfinished (7, 9)"))
    result, _ = run_query(Config(max_calls=1), "data", "question", StringIO(), environment=FakeREPL)
    assert result["status"] == "limit" and result["answer"] == ""
    assert result["unsubmitted_content"] == "(88, 99)"
    assert runner.score(result, {(88, 99)})["f1"] == 0


def test_real_queries_use_only_unlabeled_inputs_and_separate_scores(tmp_path, api, monkeypatch):
    pytest.importorskip("rlm")
    from e3 import controller

    data = Path(__file__).resolve().parents[1] / "data"
    if not (data / "contexts/trec_coarse_16384.json").exists():
        pytest.skip("Requires pinned 16K data")
    original = controller.run_query

    def run_fixture(cfg, context, question, trace):
        assert " || Label: " not in context and context.count(" || Instance: ") == 388
        return original(cfg, context, question, trace, environment=FakeREPL)

    monkeypatch.setattr(controller, "run_query", run_fixture)
    api.extend([reply("FINAL((1, 2))") for _ in range(4)])
    out = tmp_path / "results"
    report = runner.experiment(Config(variant="paper-adapted"), data, out)
    assert [q["query_id"] for q in report["queries"]] == [2, 7, 12, 19]
    assert report["failures"] == 0 and report["usage"]["total"]["call_count"] == 4
    assert len(list(out.glob("q*.jsonl"))) == 4
    assert audit(out) == dict(incomplete_queries=[], interrupted_requests=0, usage=report["usage"])
    with pytest.raises(FileExistsError):
        runner.experiment(Config(), data, out)


def test_sandbox_fails_closed_without_linux(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    with pytest.raises(RuntimeError, match="Linux"):
        runner.probe(Config())


def test_interrupted_request_is_unknown_in_offline_ledger(tmp_path, api):
    api.append(reply("answered"))
    trace = StringIO()
    ledger = Calls(Config(), trace)
    ledger.completion([])
    rows = trace.getvalue().splitlines()
    path = tmp_path / "events.jsonl"
    path.write_text(rows[0] + "\n")
    (partial,) = read_attempts(path)
    assert partial["interrupted"] and partial["normalized_cost"] is None
    path.write_text(trace.getvalue() + rows[1] + "\n")
    with pytest.raises(ValueError, match="Unmatched"):
        list(read_attempts(path))


def test_rpc_cannot_select_an_arbitrary_backend(monkeypatch, api):
    sandbox = Sandbox(Calls(Config(), StringIO()), "data")
    monkeypatch.setattr(sandbox, "write", lambda _: None)
    monkeypatch.setattr(sandbox, "read", lambda: dict(op="recursive", model="other", prompt="data"))
    with pytest.raises(ValueError, match="configured"):
        sandbox.exchange(code="call()")
    assert not sandbox.calls.records


@pytest.mark.skipif(
    sys.platform != "linux" or getattr(os, "geteuid", lambda: 0)() == 0,
    reason="Non-root Linux seccomp integration",
)
def test_real_linux_sandbox():
    runner.probe(Config())
