"""Replay timeout evidence, scoped diagnostics, and matched repeat protocols."""

import json

import pytest

from baselines import runner as base
from baselines.evidence import sha, events
from e0.protocol import load
from e3 import calls
from e5 import diagnostic
from e6 import runner
from reporting.compare import compare
from tests.test_baselines import response
from tests import test_e6_e7 as panels

fixture_data = panels.fixture_data
fake_codeact = panels.fake_codeact


def test_legacy_direct_failure_categories(tmp_path, fixture_data, monkeypatch):
    def post(port, body, timeout):
        prompt = body["messages"][0]["content"]
        if prompt.endswith("unseen-query-1"):
            raise TimeoutError("E3 inference deadline")
        if prompt.endswith("unseen-query-2"):
            return 504, b'{"usage":{"prompt_tokens":20}}'
        if prompt.endswith("unseen-query-3"):
            return 503, b'{"usage":{"prompt_tokens":30,"completion_tokens":1}}'
        return response("(9001,9002)")

    monkeypatch.setattr(calls, "post", post)
    original = tmp_path / "legacy"
    base.experiment("E5", "direct", calls.Config(request_seconds=900), fixture_data, original)
    # Recreate the historical journal format for the reporter. No typed categories.
    summary = load(original / "summary.json")
    for item in summary["queries"]:
        item.pop("failure_kind", None)
    summary.pop("timeout_failures", None)
    summary.pop("failure_kinds", None)
    for path in original.glob("*.jsonl"):
        journal = list(events(path))
        for event in journal:
            event.pop("failure_kind", None)
        path.write_text("".join(json.dumps(e) + "\n" for e in journal), encoding="utf8")
        summary["traces"][path.name] = sha(path)
    (original / "summary.json").write_text(json.dumps(summary), encoding="utf8")
    hashes = {p: sha(p) for p in original.iterdir()}
    output = tmp_path / "report"
    (run,) = compare([original], output, data=fixture_data)["runs"]
    assert [q["failure_kind"] for q in run["queries"][:4]] == [
        "inference_timeout",
        "inference_timeout",
        "inference_error",
        None,
    ]
    assert run["failure_counts"] == dict(
        inference_timeout=2, inference_error=1, reasoning_failure=0, limit=0
    )
    assert run["queries"][1]["marginal"]["normalized_cost"] == dict(
        total=None, known_sum=2800, missing_attempts=1
    )
    assert all(q["request_seconds"] == 900 for q in run["queries"])
    assert hashes == {p: sha(p) for p in original.iterdir()}
    assert "timeout_failures" in (output / "systems.csv").read_text(encoding="utf8")
    assert "inference_timeout" in (output / "queries.csv").read_text(encoding="utf8")


def test_mismatched_deadlines_and_diagnostic_are_separate(tmp_path, fixture_data, monkeypatch):
    fake_codeact(monkeypatch)
    monkeypatch.setattr(calls, "post", lambda *_: response("(9001,9002)"))
    prior, repeats, single = (tmp_path / part for part in ("prior", "repeats", "single"))
    base.experiment(
        "E5",
        "codeact",
        calls.Config(iterations=20, repl_seconds=120, request_seconds=900),
        fixture_data,
        prior,
    )
    settings = runner.config("E7", "codeact", request_seconds=1800)
    runner.experiment("E7", "codeact", settings, fixture_data, repeats)
    diagnostic.experiment("E7", settings, fixture_data, single, query_id=1, repetition=3)
    result = compare([prior, single, repeats], tmp_path / "report", data=fixture_data)
    assert len(result["runs"]) == 4
    scope = result["runs"][1]
    assert scope["seed"] == 303 and scope["run_kind"] == "diagnostic" and scope["coverage"] == 1
    assert scope["usage"]["total"]["call_count"] == 1
    for row in result["variability"]:
        assert row["n"] == 2 and row["provisional"]
        assert row["f1_seed_101"] is None
        assert row["provisional_reason"] == "E5 request timeout 900s differs from E7 1800s"
    tampered = load(single / "summary.json")
    tampered["diagnostic"]["seed"] = 101
    (single / "summary.json").write_text(json.dumps(tampered), encoding="utf8")
    with pytest.raises(ValueError, match="diagnostic evidence"):
        compare([single], tmp_path / "bad")
