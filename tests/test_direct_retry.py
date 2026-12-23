"""Selective Direct retry preserves earlier evidence and accounts for every attempt."""

from dataclasses import replace
import json

import pytest

from baselines import runner
from baselines.evidence import events, sha
from e0.protocol import load, write_new
from e3 import calls
from e5 import retry_direct
from reporting.compare import compare
from tests.test_baselines import response
from tests import test_e1 as fixtures

fixture_data = fixtures.fixture_data


def _qid(body):
    return int(body["messages"][0]["content"].rsplit("unseen-query-", 1)[1])


def test_retry_failed_only_and_keep_original_usage(fixture_data, tmp_path, monkeypatch):
    old = tmp_path / "old"
    new = tmp_path / "new"
    cfg = calls.Config(root="Qwen3-8B", seed=135, request_seconds=900)
    requests = []

    def initial(port, body, timeout):
        requests.append((_qid(body), body, timeout))
        if _qid(body) == 3:
            raise TimeoutError("old inference timeout")
        if _qid(body) == 4:
            return response("partial result", finish="length")
        return response("(9001,9002)")

    monkeypatch.setattr(calls, "post", initial)
    original_summary = runner.experiment("E5", "direct", cfg, fixture_data, old)
    assert original_summary["failures"] == 2
    original_hashes = retry_direct.hashes(old)

    def retry(port, body, timeout):
        requests.append((_qid(body), body, timeout))
        return response("(9001,9002)")

    monkeypatch.setattr(calls, "post", retry)
    new_cfg = replace(cfg, request_seconds=1800, root_port=9999)
    retry_direct.experiment(new_cfg, fixture_data, new, source=old, check=True)
    assert len(requests) == 20 and not new.exists()
    summary = retry_direct.experiment(new_cfg, fixture_data, new, source=old)
    assert [qid for qid, _, _ in requests[20:]] == [3, 4]
    assert all(timeout == 1800 for _, _, timeout in requests[20:])
    assert requests[20][1] == requests[2][1]
    assert requests[21][1] == requests[3][1]
    assert summary["failures"] == 0
    assert summary["usage"]["total"]["normalized_cost"] == {
        "known_sum": 21 * 900,
        "total": None,
        "missing_attempts": 1,
    }
    assert summary["original_usage"]["total"]["call_count"] == 20
    assert summary["new_usage"]["total"]["call_count"] == 2
    assert summary["selected_usage"]["total"]["call_count"] == 20
    assert retry_direct.hashes(old) == original_hashes == retry_direct.hashes(new / "original")
    p = load(new / "protocol.json")
    assert p["direct_retry"]["retried"] == [3, 4]
    assert all(
        sha(new / f"q{qid:02d}.jsonl") == sha(old / f"q{qid:02d}.jsonl")
        for qid in p["direct_retry"]["carried"]
    )
    assert p["direct_retry"]["original_status"]["3"] == "failed"
    results, earlier, fresh, selected, old_by_qid = retry_direct.read_retry(new, p)
    assert len(results) == len(selected) == len(earlier) == 20 and len(fresh) == 2
    assert old_by_qid[3][0]["missing_usage"]
    assert old_by_qid[4][0]["normalized_cost"] == 900
    row = compare([new], tmp_path / "report", data=fixture_data)["runs"][0]
    for key in ("usage", "original_usage", "new_usage", "selected_usage"):
        assert row[key] == summary[key]
    assert row["queries"][2]["original_failure_kind"] == "inference_timeout"
    with pytest.raises(ValueError, match="settings or sources"):
        retry_direct.experiment(replace(new_cfg, seed=136), fixture_data, tmp_path / "bad", source=old)
    with pytest.raises(ValueError, match="outside"):
        retry_direct.experiment(new_cfg, fixture_data, old / "nested", source=old)
    with pytest.raises(ValueError, match="one retry layer"):
        retry_direct.experiment(new_cfg, fixture_data, tmp_path / "second", source=new)
    with (new / "original" / "q03.jsonl").open("a") as stream:
        stream.write("\n")
    with pytest.raises(ValueError):
        retry_direct.read_retry(new, p)


def test_interrupted_and_unstarted_queries(fixture_data, tmp_path, monkeypatch):
    old = tmp_path / "old"
    old.mkdir()
    cfg = calls.Config(request_seconds=900)
    write_new(old / "protocol.json", runner.protocol("E5", "direct", cfg))
    context, records, questions = runner.inputs(fixture_data)
    monkeypatch.setattr(calls, "post", lambda *_: response("(9001,9002)"))
    for qid in (1, 2):
        with (old / f"q{qid:02d}.jsonl").open("x", encoding="utf8") as trace:
            runner.run_query(cfg, "direct", qid, context, records, questions[qid], trace)
    # Query 2 logged a request but the scheduler terminated the process before a response.
    interrupted = old / "q02.jsonl"
    rows = list(events(interrupted))[:2]
    interrupted.write_text(
        "".join(json.dumps(row) + "\n" for row in rows) + '{"event":"response"',
        encoding="utf8",
    )
    (old / "q03.jsonl").touch()  # Opened, but interrupted before the task was written.
    original_hashes = retry_direct.hashes(old)
    seen = []

    def retry(port, body, timeout):
        seen.append(_qid(body))
        return response("(9001,9002)")

    monkeypatch.setattr(calls, "post", retry)
    out = tmp_path / "retry"
    summary = retry_direct.experiment(replace(cfg, request_seconds=1800), fixture_data, out, source=old)
    meta = load(out / "protocol.json")["direct_retry"]
    assert meta["carried"] == [1]
    assert meta["original_status"]["2"] == meta["original_status"]["3"] == "interrupted"
    assert meta["original_status"]["4"] == "not_started"
    assert seen == list(range(2, 21))
    assert summary["usage"]["total"]["call_count"] == 21
    assert summary["usage"]["total"]["normalized_cost"]["missing_attempts"] == 1
    assert summary["usage"]["total"]["normalized_cost"]["known_sum"] == 20 * 4250
    assert retry_direct.hashes(old) == original_hashes
    assert sha(out / "original" / "q02.jsonl") == sha(interrupted)
    row = compare([out], tmp_path / "report", data=fixture_data)["runs"][0]
    assert row["usage"] == summary["usage"]
    assert row["queries"][1]["original_status"] == "interrupted"
    assert row["original_elapsed_seconds"] is None


def test_retry_noop_rejects_already_successful_run(fixture_data, tmp_path, monkeypatch):
    cfg = calls.Config(request_seconds=900)
    old = tmp_path / "old"
    monkeypatch.setattr(calls, "post", lambda *_: response("(9001,9002)"))
    runner.experiment("E5", "direct", cfg, fixture_data, old)
    monkeypatch.setattr(calls, "post", lambda *_: pytest.fail("Successful query repeated"))
    out = tmp_path / "retry"
    with pytest.raises(ValueError, match="No retry needed"):
        retry_direct.experiment(replace(cfg, request_seconds=1800), fixture_data, out, source=old)
    assert not out.exists()
