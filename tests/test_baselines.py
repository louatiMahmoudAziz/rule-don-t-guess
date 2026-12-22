"""Offline synthetic 388-row comparisons with every HTTP request intercepted."""

from io import StringIO
import json
import sys

import pytest

from baselines import runner
from baselines.chat import Chat
from baselines.evidence import events, sha
from e1 import inference
from e1.__main__ import experiment as e1
from e3 import calls
from e3.__main__ import experiment as e3
from e3.calls import Config, Limit
from e4 import methods as lam
from e5 import methods
from inference_cost import CostModel
from reporting.compare import compare
from tests.test_e1 import answer, reply, SETTINGS, URL

from tests import test_e1 as fixtures

fixture_data = fixtures.fixture_data


def response(text=None, actions=None, finish=None, usage=True):
    msg = dict(role="assistant", content=text)
    if actions:
        msg["tool_calls"] = actions
    obj = dict(
        choices=[dict(message=msg, finish_reason=finish or ("tool_calls" if actions else "stop"))]
    )
    if usage:
        obj["usage"] = dict(
            prompt_tokens=10, completion_tokens=5, prompt_tokens_details={"cached_tokens": 7}
        )
    return 200, json.dumps(obj).encode()


@pytest.fixture(autouse=True)
def api(monkeypatch):
    requests = []

    def mock(port, body, timeout):
        requests.append(body)
        assert "|| Label:" not in json.dumps(body)
        assert body["chat_template_kwargs"] == {"enable_thinking": False}
        prompt = body["messages"][0]["content"]
        if "Questions:\n" in prompt:
            return response(answer(body))
        if "Single digit:" in prompt:
            return response("5")
        if "translate a question" in prompt:
            return response(
                json.dumps(
                    dict(
                        symmetric=True,
                        roles=[
                            dict(
                                mode="all", conditions=[dict(label="DESC", op=">=", n=1)], date_rules=[]
                            )
                        ],
                    )
                )
            )
        return response("(9001, 9002)")

    monkeypatch.setattr(calls, "post", mock)
    monkeypatch.setattr(inference, "post", lambda *a: pytest.fail("Unexpected E1 call"))
    return requests


@pytest.mark.parametrize("variant,expect", [("public", False), ("forced-qa", True)])
def test_public_detector_and_private_transport(api, variant, expect):
    pytest.importorskip("rlm")
    trace = StringIO()
    result, attempts = runner.run_query(Config(), variant, 2, "records", [], "special task?", trace)
    assert result["status"] == "submitted", result
    assert result["details"]["detected"] == "extraction"
    assert result["details"]["selected"] == ("qa" if expect else "extraction")
    assert result["details"]["question_in_prompts"] == [expect]
    assert len(attempts) == len(api) == 2
    assert "_e4_private_lambda" not in sys.modules
    assert "lambda_rlm_result" in trace.getvalue()


def test_algorithm5_matches_independent_oracle_and_reuse(fixture_data, tmp_path, api):
    out = tmp_path / "four"
    report = runner.experiment("E4", "pairwise", Config(), fixture_data, out)
    assert report["mean_f1"] == 1 and len(api) == 4 * 16
    assert all("unseen-query" not in str(body) for body in api)
    assert all(body["response_format"]["json_schema"]["strict"] for body in api)
    assert [q["query_id"] for q in report["queries"]] == [2, 7, 12, 19]
    trace = list(events(out / "q02.jsonl"))
    assert {"split", "labels", "parse", "filter", "cross"} <= {r["event"] for r in trace}
    with pytest.raises(ValueError, match="Incompatible prior"):
        runner.experiment("E5", "pairwise", Config(seed=102), fixture_data, tmp_path / "bad", reuse=out)
    full = tmp_path / "full"
    s = runner.experiment("E5", "pairwise", Config(root_port=9999), fixture_data, full, reuse=out)
    assert s["mean_f1"] == 1 and len(api) == 20 * 16
    assert s["usage"]["total"]["call_count"] == 320
    assert s["new_usage"]["total"]["call_count"] == 256
    assert sha(out / "q12.jsonl") == sha(full / "q12.jsonl")
    with pytest.raises(FileExistsError):
        runner.experiment("E4", "pairwise", Config(), fixture_data, out)
    assert len(compare([out, full], tmp_path / "audit", data=fixture_data)["runs"]) == 2


def test_schema_retry_and_failed_records(fixture_data, monkeypatch):
    _, records, _ = runner.inputs(fixture_data)
    monkeypatch.setattr(calls, "post", lambda *_: response('{"items":[]}'))
    chat = Chat(Config(), StringIO())
    prediction, details = lam.pairwise(chat, records[:4], 2)
    assert not prediction and details["failed_records"] == 4
    assert len(chat.records) == 3
    assert any("invalid_labels" in line for line in chat.trace.getvalue().splitlines())


def tool(name, **params):
    return dict(type="function", id="action", function=dict(name=name, arguments=json.dumps(params)))


def test_native_tool_feedback_and_trace(tmp_path, monkeypatch):
    code = "print(1)" + " " * 6000
    feedback = "x" * 22000

    class Worker:
        def __init__(self, chat, context):
            assert context == ""
            self.chat = chat

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def exchange(self, **command):
            assert command["code"] == code
            calls.emit(self.chat.trace, "repl_result", stdout=feedback)
            return dict(stdout=feedback, stderr="")

    monkeypatch.setattr(methods, "Sandbox", Worker)
    replies = iter(
        [
            response(actions=[tool("run_python", code=code)]),
            response(actions=[tool("submit_answer", answer="(3,4)")]),
        ]
    )
    monkeypatch.setattr(calls, "post", lambda *_: next(replies))
    path = tmp_path / "trace"
    with path.open("x") as stream:
        result, attempts = runner.run_query(Config(), "codeact", 1, "CTX", [], "Q", stream)
    rows = list(events(path))
    assert result["answer"] == "(3,4)" and len(attempts) == 2
    assert any(r.get("stdout") == feedback for r in rows)
    body = [r["body"] for r in rows if r["event"] == "request"][-1]
    assert body["messages"][1]["content"] == "CTX\nQ"
    assert body["tools"][0]["function"]["parameters"]["type"] == "object"
    assert "2000 chars truncated" in body["messages"][-1]["content"]
    assert any(r.get("arguments", {}).get("code") == code for r in rows)
    with pytest.raises(RuntimeError, match="no model"):
        Chat(Config(), StringIO()).recursive("ignored")


def test_retries_unknown_truncation_limits(monkeypatch):
    monkeypatch.setattr(calls.time, "sleep", lambda _: None)
    replies = iter([(503, b"{}"), response("partial", finish="length")])
    monkeypatch.setattr(calls, "post", lambda *_: next(replies))
    result, attempts = runner.run_query(Config(retries=1), "direct", 1, "X", [], "Y", StringIO())
    assert result["status"] == "failed" and result["answer"] == ""
    assert "Truncated" in result["error"]
    assert [a["retry"] for a in attempts] == [0, 1]
    assert result["usage"]["total"]["normalized_cost"] == dict(
        total=None, known_sum=4250, missing_attempts=1
    )
    with pytest.raises(Limit):
        Chat(Config(max_cost=1), StringIO()).ask("direct", "blocked")


@pytest.mark.parametrize("variant,cap", [("ours-10", 38), ("ours-full", 388)])
def test_live_interpret_cache_and_verification(fixture_data, tmp_path, api, variant, cap):
    cache = tmp_path / "cache"
    runner.experiment("E5", "cheap-cache", Config(root="Qwen3-4B"), fixture_data, cache)
    assert len(api) == 16
    out = tmp_path / variant
    report = runner.experiment("E5", variant, Config(), fixture_data, out, cache=cache)
    assert not report["failures"], report["queries"][0]
    assert all(q["details"]["max_verified"] == cap for q in report["queries"])
    assert all(0 < q["details"]["verified"] <= cap for q in report["queries"])
    assert report["usage"]["total"]["call_count"] == len(api)
    assert report["shared_usage"]["total"]["call_count"] == 16
    row = compare([out], tmp_path / "compare", data=fixture_data)["runs"][0]
    q = row["queries"][0]
    assert q["standalone"]["call_count"] == q["marginal"]["call_count"] + 16
    assert row["usage"]["total"]["call_count"] == len(api)
    with (cache / "shared.jsonl").open("a") as f:
        f.write("\n")
    with pytest.raises(ValueError, match="modified"):
        runner.experiment("E5", variant, Config(), fixture_data, tmp_path / "bad", cache=cache)


def test_comparison_replays_e1_e3_e4_e5(fixture_data, tmp_path, monkeypatch, api):
    pytest.importorskip("rlm")
    from e3 import controller

    strong, rlm, public, direct, full = [
        tmp_path / n for n in ("strong", "rlm", "public", "direct", "full")
    ]
    monkeypatch.setattr(inference, "post", lambda endpoint, body, timeout: (200, reply(answer(body))))
    e1(fixture_data, strong, URL, SETTINGS, rates=CostModel("Qwen3-8B", 1, 5))

    def fake_rlm(cfg, context, question, trace):
        calls.emit(trace, "task", context=context, question=question)
        client = calls.Calls(cfg, trace)
        client.completion([dict(role="user", content=question)])
        client.recursive("subtask")
        row = dict(
            status="fallback",
            answer="(9001,9002)",
            method="iteration_fallback",
            latency_seconds=1,
            usage=calls.accounting(client.records),
        )
        calls.emit(trace, "query_end", **row)
        return row, client.records

    monkeypatch.setattr(controller, "run_query", fake_rlm)
    e3(Config(), fixture_data, rlm)
    runner.experiment("E4", "public", Config(), fixture_data, public)
    runner.experiment("E5", "direct", Config(), fixture_data, direct)
    runner.experiment("E5", "rlm", Config(), fixture_data, full, reuse=rlm)
    assert len(api) == 8 + 8 + 20 + 32
    assert api[16]["messages"][0]["content"].endswith("\nunseen-query-1")
    paths = [strong, rlm, public, direct, full]

    def hashes():
        return {f: sha(f) for p in paths for f in p.rglob("*") if f.is_file()}

    before = hashes()
    dest = tmp_path / "tables"
    rows = compare(paths, dest, data=fixture_data)["runs"]
    assert before == hashes()
    assert [r["coverage"] for r in rows] == [20, 20, 20, 4, 4, 20, 20]
    assert rows[0]["usage"]["total"]["normalized_cost"]["total"] == 16 * 21 * 60
    assert rows[0]["queries"][0]["marginal"]["call_count"] == 0
    assert rows[3]["fallbacks"] == 4
    assert rows[-1]["usage"]["by_role"]["recursive"]["call_count"] == 20
    assert rows[-1]["new_usage"]["total"]["call_count"] == 32
    assert len((dest / "queries.csv").read_text().splitlines()) == 109
    with pytest.raises(ValueError):
        compare(paths, strong / "reports")
    with pytest.raises(ValueError):
        compare([public, public], tmp_path / "duplicate")
    with pytest.raises(FileExistsError):
        compare(paths, dest)
    with (direct / "q01.jsonl").open("a") as f:
        f.write("\n")
    with pytest.raises(ValueError, match="Modified"):
        compare(paths, tmp_path / "bad")


@pytest.mark.parametrize("name", ["E4", "E5"])
def test_login_node_guard(name, monkeypatch):
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    monkeypatch.setattr(sys, "argv", [name, "--variant", "public", "--out", "never"])
    with pytest.raises(SystemExit) as error:
        runner.main(name)
    assert error.value.code == 2
