"""Single-query diagnostics exercise the real CodeAct runner with offline HTTP fixtures."""

from dataclasses import replace

import pytest

from baselines import runner as base
from baselines.evidence import events, sha
from e0.protocol import load
from e3 import calls
from e3.__main__ import score
from e5 import diagnostic, methods
from e6 import panel, runner
from oolong_pairs import systems
from tests import test_baselines as cases
from tests import test_e6_e7 as panels

fixture_data = panels.fixture_data
both = panels.both


def settings(name, timeout=1800):
    if name == "E5":
        return calls.Config(iterations=20, repl_seconds=120, request_seconds=timeout)
    return replace(runner.config(name, "codeact"), request_seconds=timeout)


@pytest.mark.parametrize(
    "name,qid,repetition,seed,window",
    [
        ("E5", 7, None, 101, 32768),
        ("E6", 4, None, 101, 40960),
        ("E7", 20, None, 202, 32768),
        ("E7", 20, 3, 303, 32768),
    ],
)
def test_one_query(tmp_path, both, monkeypatch, name, qid, repetition, seed, window):
    requests = []
    panels.fake_codeact(monkeypatch)

    def post(port, body, timeout):
        requests.append(body)
        assert port == 8100
        assert timeout == 1800
        assert body["seed"] == seed
        assert body["model"] == "Qwen3-32B"
        assert body["max_tokens"] == 8192
        assert body["temperature"] == 0.7 and body["top_p"] == 1.0
        assert body["chat_template_kwargs"] == {"enable_thinking": False}
        assert body["tools"] == methods.TOOLS and body["tool_choice"] == "auto"
        assert body["messages"][0] == {
            "role": "system",
            "content": systems.CODEACT_GEMINI_SYSTEM,
        }
        context, _, questions = base.inputs(both) if name == "E5" else panel.inputs(both, name)
        assert body["messages"][1] == {"role": "user", "content": context + "\n" + questions[qid]}
        assert "|| Label:" not in str(body)
        return cases.response("(9001,9002)")

    monkeypatch.setattr(calls, "post", post)
    out = tmp_path / "diagnostic"
    cfg = settings(name)
    report = diagnostic.experiment(name, cfg, both, out, query_id=qid, repetition=repetition)
    p = load(out / "protocol.json")
    spec = p["diagnostic"]
    assert spec == report["diagnostic"]
    assert spec["query_id"] == qid and spec["seed"] == seed
    assert p["queries"] == (list(range(1, 21)) if name == "E5" else list(panel.IDS))
    assert p["settings"]["seed"] == 101
    assert p["settings"]["context_limit"] == window
    assert p["settings"]["request_seconds"] == 1800
    assert len(requests) == 1
    assert [q["query_id"] for q in report["queries"]] == [qid]
    trace = out / f"q{qid:02d}.jsonl"
    assert report["traces"] == {trace.name: sha(trace)}
    assert list(events(trace))[-1]["status"] == "submitted"
    assert report["new_usage"] == report["usage"]
    assert report["shared_usage"]["total"]["call_count"] == 0
    assert report["usage"]["total"]["normalized_cost"]["total"] == 4250
    targets = panel.references(both)[1] if name == "E6" else base.benchmark.references(both)[3]
    assert report["queries"][0]["pairs"] == score(report["queries"][0], targets[qid])
    before = {path: sha(path) for path in out.iterdir()}
    with pytest.raises(FileExistsError):
        diagnostic.experiment(name, cfg, both, out, query_id=qid, repetition=repetition)
    assert before == {path: sha(path) for path in out.iterdir()}


def test_validation_and_preflight(tmp_path, both, monkeypatch):
    monkeypatch.setattr(calls, "post", lambda *a: pytest.fail("Diagnostic preflight called inference"))
    out = tmp_path / "diagnostic"
    cfg = settings("E7")
    with pytest.raises(ValueError, match="query set"):
        diagnostic.experiment("E7", cfg, both, out, query_id=2)
    with pytest.raises(ValueError, match="schedule"):
        diagnostic.experiment("E7", cfg, both, out, query_id=1, repetition=1)
    diagnostic.experiment("E7", cfg, both, out, query_id=1, repetition=3, check=True)
    assert not out.exists()


def test_failed_diagnostic_retains_partial_accounting(tmp_path, both, monkeypatch):
    panels.fake_codeact(monkeypatch)

    def post(port, body, timeout):
        assert timeout == 2400
        raise TimeoutError("socket timed out")

    monkeypatch.setattr(calls, "post", post)
    out = tmp_path / "diagnostic"
    report = diagnostic.experiment("E5", settings("E5", 2400), both, out, query_id=2)
    assert report["failures"] == 1
    row = report["queries"][0]
    assert row["pairs"]["f1"] == 0
    assert row["failure_kind"] == "inference_timeout"
    totals = report["usage"]["total"]
    assert totals["call_count"] == 1
    assert totals["normalized_cost"]["missing_attempts"] == 1
    assert totals["normalized_cost"]["total"] is None
    journal = list(events(out / "q02.jsonl"))
    assert journal[-1]["error"]
    assert journal[-1]["failure_kind"] == "inference_timeout"
