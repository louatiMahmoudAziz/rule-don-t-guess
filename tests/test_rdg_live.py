"""HTTP boundary tests for live RDG. No network or model server required."""

import json
import sys
from http.client import IncompleteRead
from io import BytesIO

import pytest

from rdg.__main__ import main
from rdg.backends import Chat, ModelBackend, ModelGenerator
from rdg.contracts import Contract, Cost
from rdg.engine import Session
from rdg.graph import FAIL, Graph, Item, Op
from rdg.routes import Route
from rdg.tasks import interpret
from scripts import compare_rdg

URL = "http://localhost:8000/v1/chat/completions"
VALID = '[{"id":0,"probabilities":[0.75,0.25]}]'


def reply(content, *, tokens=13, finish="stop"):
    choice = {"message": {"content": content, "reasoning_content": "private-reasoning"}}
    if finish is not None:
        choice["finish_reason"] = finish
    return json.dumps({"choices": [choice], "usage": {"total_tokens": tokens}}).encode()


def http(monkeypatch, *responses):
    requests = []

    def respond(req, timeout):
        assert req.full_url == URL and req.method == "POST"
        assert 0 < timeout <= 60
        requests.append(json.loads(req.data))
        assert len(requests) <= len(responses), "unexpected extra HTTP attempt"
        response = responses[len(requests) - 1]
        if isinstance(response, Exception):
            raise response
        return BytesIO(response)

    monkeypatch.setattr("urllib.request.urlopen", respond)
    return requests


def live(contract, *, planner=False):
    model = Chat(URL, "Qwen3-8B", 100, 40, micros_per_token=2, disable_thinking=True)
    task = interpret("count:a", labels=("a", "b"))
    backend = ModelBackend(model, model, task.labels, "classify")
    return Session(
        Graph(task, [Item("record", 7)]), contract, backend, ModelGenerator(model) if planner else None
    )


def cli(monkeypatch, tmp_path, *flags):
    source, contract, trace = (tmp_path / name for name in ("items.json", "run.json", "trace.json"))
    source.write_text('[{"text":"secret-prompt","key":1}]')
    contract.write_text('{"verifications":1}')
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rdg",
            "--input",
            str(source),
            "--contract",
            str(contract),
            "--task",
            "count:LOC",
            "--classifier",
            "base",
            "--verifier",
            "check",
            "--endpoint",
            URL,
            "--token-bound",
            "100",
            "--max-output",
            "40",
            "--trace",
            str(trace),
            *flags,
        ],
    )
    status = main()
    return status, json.loads(trace.read_text(encoding="utf-8"))


@pytest.mark.parametrize("disabled", [False, True])
def test_cli_thinking_is_opt_in_for_every_live_role(monkeypatch, tmp_path, disabled):
    labels = '[{"id":0,"probabilities":[0.1,0.1,0.1,0.1,0.5,0.1]}]'
    requests = http(monkeypatch, reply(labels, finish=None), reply("[[0]]"), reply(labels))
    flags = ["--disable-thinking"] if disabled else []
    status, trace = cli(monkeypatch, tmp_path, "--policy", "model", "--planner", "planner", *flags)
    assert status == 0 and trace["result"]["output"] == "1"
    assert trace["result"]["spent"] == {"tokens": 39, "micros": 0, "calls": 3}
    assert trace["planning_cost"]["tokens"] == 13
    assert trace.get("disable_thinking", False) is disabled
    assert [r["model"] for r in requests] == ["base", "planner", "check"]
    for body in requests:
        if disabled:
            assert body.pop("chat_template_kwargs") == {"enable_thinking": False}
        assert set(body) == {"model", "temperature", "max_tokens", "messages"}
        assert body["temperature"] == 0 and body["max_tokens"] == 40


def test_comparison_planner_passes_flag(monkeypatch, tmp_path):
    requests = http(monkeypatch, reply("[[0]]"))
    contract = tmp_path / "run.json"
    contract.write_text('{"verifications":1}')
    out = tmp_path / "report.jsonl"

    def compare(root, window, tasks, c, seeds, planner, policies=None):
        planner.request("plan", {}, None)
        yield dict(
            task="count:LOC",
            policy="model",
            seed=0,
            status="complete",
            metric="absolute_error",
            score=0,
            verifications=1,
        )

    monkeypatch.setattr(compare_rdg, "compare", compare)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "compare_rdg",
            str(tmp_path),
            "--contract",
            str(contract),
            "--out",
            str(out),
            "--endpoint",
            URL,
            "--planner",
            "model",
            "--token-bound",
            "2048",
            "--disable-thinking",
        ],
    )
    compare_rdg.main()
    assert requests[0]["chat_template_kwargs"] == {"enable_thinking": False}
    assert json.loads(out.read_text())["config"]["disable_thinking"] is True


@pytest.mark.parametrize(
    ("response", "category", "tokens"),
    [
        (b"not-json", "response_json_decode_error", 100),
        (b'{"choices":[],"usage":{"total_tokens":23}}', "response_schema_error", 23),
        (b'{"choices":[]}', "response_schema_error", 100),
        (reply(None), "response_schema_error", 13),
        (reply(VALID, tokens=True), "response_schema_error", 100),
        (reply(VALID, tokens=0), "response_schema_error", 100),
        (reply(VALID, tokens="13"), "response_schema_error", 100),
        (reply("<think>...</think>" + VALID), "content_json_decode_error", 13),
        (reply("["), "content_json_decode_error", 13),
        (reply(""), "content_json_decode_error", 13),
        (reply(VALID + " extra"), "content_json_decode_error", 13),
        (reply('[{"id":1,"id":0,"probabilities":[1,0]}]'), "content_json_decode_error", 13),
        (reply('[{"id":0,"probabilities":[NaN,0]}]'), "content_json_decode_error", 13),
        (reply("{}"), "content_schema_error", 13),
        (reply("[]"), "content_schema_error", 13),
        (reply('[{"id":false,"probabilities":[1,0]}]'), "content_schema_error", 13),
        (reply('[{"id":0,"probabilities":[0.9]}]'), "content_schema_error", 13),
        (reply('[{"id":0,"probabilities":[0.9,0.3]}]'), "content_schema_error", 13),
        (reply('[{"id":0,"probabilities":[-0.1,1.1]}]'), "content_schema_error", 13),
        (reply('[{"id":0,"probabilities":[true,0]}]'), "content_schema_error", 13),
        (reply('[{"id":0,"probabilities":["1",0]}]'), "content_schema_error", 13),
        (reply(VALID, finish="length"), "truncated_response", 13),
        (reply("[", finish="length"), "truncated_response", 13),
        (reply(None, finish="length"), "truncated_response", 13),
        (IncompleteRead(b"partial"), "truncated_response", 100),
        (TimeoutError(), "TimeoutError", 100),
    ],
)
def test_bad_classification_abstains_and_charges_once(monkeypatch, response, category, tokens):
    requests = http(monkeypatch, response)
    run = live(Contract(0))
    result = run.run()
    assert len(requests) == 1 and result.spent == Cost(tokens, 2 * tokens, 1)
    assert result.status == "abstained" and result.output is None
    assert run.events[0].receipt.error.startswith(category)
    assert run.graph.observation(0).label == FAIL


def test_invalid_second_row_rejects_entire_batch(monkeypatch):
    requests = http(
        monkeypatch, reply('[{"id":0,"probabilities":[1,0]},{"id":9,"probabilities":[0,1]}]')
    )
    backend = live(Contract(0)).backend
    batch = backend.predict(Route(Op.CLASSIFY, (0, 1), "batch"), (Item("a", 1), Item("b", 2)), None)
    assert len(requests) == 1 and batch.cost == Cost(13, 26, 1)
    assert [obs.label for obs in batch.observations] == [FAIL, FAIL]
    assert "content_schema_error" in batch.error


def test_verification_cutoff_keeps_classification_and_consumes_attempt(monkeypatch):
    requests = http(
        monkeypatch, reply(VALID), reply('[{"id":0,"probabilities":[0,1]}]', tokens=22, finish="length")
    )
    run = live(Contract(1, max_residual=0))
    result = run.run()
    assert len(requests) == 2 and result.spent == Cost(35, 70, 2)
    assert result.verifications == 1 and result.failed_verifications == (0,)
    assert run.graph.observation(0).label == "a"
    assert run.events[-1].receipt.error == "truncated_response: finish_reason=length"
    assert result.status == "abstained" and result.output is None


@pytest.mark.parametrize(
    ("response", "category"),
    [
        (reply("[[0]]", finish="length"), "truncated_response"),
        (reply("[["), "content_json_decode_error"),
        (reply("[[false]]"), "content_schema_error"),
    ],
)
def test_planner_failure_is_charged_without_verification(monkeypatch, response, category):
    requests = http(monkeypatch, reply(VALID), response)
    run = live(Contract(1), planner=True)
    result = run.run()
    assert result.status == "failed" and category in result.reason
    assert result.verifications == 0 and len(requests) == 2
    assert run.planning_cost == Cost(13, 26, 1) and result.spent == Cost(26, 52, 2)


def test_live_reservation_blocks_request_and_overrun_is_reported(monkeypatch):
    requests = http(monkeypatch, reply("[", tokens=101))
    assert live(Contract(0, max_tokens=99)).run().status == "abstained"
    assert not requests
    result = live(Contract(0)).run()
    assert result.reason == "model exceeded its reservation"
    assert len(requests) == 1 and result.spent == Cost(101, 202, 1)


@pytest.mark.parametrize("enabled", [False, True])
def test_raw_previews_are_bounded_opt_in_and_separate_from_trace(
    monkeypatch, tmp_path, caplog, capsys, enabled
):
    monkeypatch.setenv("RDG_API_KEY", "secret-header")
    content = "secret-reply\n" + "x" * 2000 + "secret-tail"
    requests = http(monkeypatch, reply(content), reply(content))
    flags = ["--log-raw-responses"] if enabled else []
    status, trace = cli(monkeypatch, tmp_path, *flags)
    assert status == 2 and len(requests) == 2
    assert trace["result"]["status"] == "abstained"
    assert trace["result"]["spent"]["tokens"] == 26
    assert all(e["receipt"]["error"].startswith("content_json_decode_error") for e in trace["events"])
    assert "secret-reply" not in json.dumps(trace) + capsys.readouterr().out
    assert "Classify failed" in caplog.text and "Verify failed" in caplog.text
    for secret in ("secret-header", "secret-tail", "secret-prompt", "private-reasoning"):
        assert secret not in caplog.text
    previews = [m.split("(preview) ")[1] for m in caplog.messages if "(preview)" in m]
    if enabled:
        assert len(previews) == 2
        assert all(s.startswith("secret-reply\\n") and len(s) == 512 for s in previews)
    else:
        assert not previews and "secret-reply" not in caplog.text
