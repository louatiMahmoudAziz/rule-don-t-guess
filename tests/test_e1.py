"""Offline E1 contract tests. All POSTs are intercepted, even when pilot data is available."""

from __future__ import annotations

from dataclasses import replace
from datetime import date
import json
from pathlib import Path
import sys

import pytest

from e1 import benchmark, checkpoints, inference
from e1.__main__ import experiment, main
from e1.inference import Settings
from inference_cost import CostModel
from oolong_pairs import records
from scripts import classify
from tests.reference import brute_force_pairs

URL = "http://127.0.0.1:8123/v1/chat/completions"
SETTINGS = Settings("Qwen/Qwen3-8B", disable_thinking=True)


@pytest.fixture
def fixture_data(tmp_path, monkeypatch):
    """Use the independent brute-force oracle to make a small-user 388-row fixture."""
    root = tmp_path / "data"
    (root / "contexts").mkdir(parents=True)
    (root / "pairs").mkdir()
    rows = [
        (date(2023, 1, 6), 9000 + i % 18, f"question-{i} ?", records.LABELS[i % 6]) for i in range(388)
    ]
    plain = [f"Date: {d} || User: {u} || Instance: {text}" for d, u, text, _ in rows]
    ctx = dict(
        context_len=16384,
        context_window_id=12,
        text="\n".join(plain),
        text_with_labels="\n".join(f"{line} || Label: {r[3]}" for line, r in zip(plain, rows)),
    )
    items = [
        dict(
            id=str(q),
            question=f"unseen-query-{q}",
            answer=[f"({a}, {b})" for a, b in sorted(brute_force_pairs(q, rows))],
        )
        for q in range(1, 21)
    ]
    (root / "contexts/trec_coarse_16384.json").write_text(json.dumps(ctx))
    (root / "pairs/oolong-pairs-16384.json").write_text(json.dumps(items))
    # Only the test fixture replaces the historical file fingerprints.
    monkeypatch.setattr(benchmark, "CONTEXT_SHA", benchmark.digest(ctx))
    monkeypatch.setattr(benchmark, "PAIRS_SHA", benchmark.digest(items))
    return root


def ids(payload):
    prompt = payload["messages"][0]["content"]
    return [int(line.split(":")[0]) for line in prompt.split("Questions:\n")[1].splitlines()]


def answer(payload, *, offset=0):
    return json.dumps(
        {
            "items": [
                dict(id=i, label=records.LABELS[(i + offset) % 6], confidence=0.81) for i in ids(payload)
            ]
        }
    )


def reply(content, *, finish="stop", tokens=21):
    return json.dumps(
        dict(
            model="snapshot-1",
            id="call",
            usage=dict(prompt_tokens=10, completion_tokens=tokens - 10, total_tokens=tokens),
            choices=[dict(finish_reason=finish, message=dict(content=content))],
        )
    ).encode()


@pytest.fixture(autouse=True)
def mock_api(monkeypatch):
    calls = []

    class Connection:
        def __init__(self, host, port, timeout):
            assert (host, port, timeout) == ("127.0.0.1", 8123, 600)

        def request(self, method, path, body, headers):
            assert method == "POST" and path == "/v1/chat/completions"
            assert headers["Authorization"] == "Bearer private-test-token"
            calls.append(json.loads(body))
            self.payload = calls[-1]

        def getresponse(self):
            return self

        status = 200

        def read(self):
            return reply(answer(self.payload))

        def close(self):
            pass

    monkeypatch.setattr(inference.http.client, "HTTPConnection", Connection)
    monkeypatch.setattr(inference.http.client, "HTTPSConnection", Connection)
    monkeypatch.setenv("E1_API_KEY", "private-test-token")
    monkeypatch.setattr(checkpoints.time, "sleep", lambda _: None)
    return calls


def test_three_full_independent_passes(fixture_data, tmp_path, monkeypatch, mock_api):
    output = tmp_path / "trial"
    seen = []
    original = classify.parse

    def spy(text, chunk):
        assert all(set(vars(r)) == {"idx", "text"} for r in chunk)
        seen.append(len(chunk))
        return original(text, chunk)

    monkeypatch.setattr(classify, "parse", spy)
    report = experiment(fixture_data, output, URL, SETTINGS)
    assert seen == ([25] * 15 + [13]) * 3
    assert len(mock_api) == 48 and len({b["seed"] for b in mock_api}) == 48
    assert report["aggregate"]["macro_f1"] == dict(mean=1, sample_sd=0)
    cost = report["aggregate"]["cost"]
    assert cost["call_count"] == 48
    assert cost["input_tokens"]["total"] == 48 * 10
    assert cost["output_tokens"]["total"] == 48 * 11
    assert cost["normalized_cost"]["total"] == 48 * 1260
    assert cost["by_model"]["Qwen3-8B"]["normalized_cost"]["total"] == 48 * 1260
    assert checkpoints.read(output / "summary.json") == report
    protocol = checkpoints.read(output / "protocol.json")["protocol"]
    assert protocol["semantics"] == dict(strict_dates=True, vacuous_date_ok=True)
    assert protocol["settings"]["seeds"] == [101, 202, 303]
    assert protocol["cost_accounting"] == dict(
        model="Qwen3-8B",
        input_coefficient=60,
        output_coefficient=60,
        cached_input="full_rate",
        version=1,
    )
    assert "inference_cost.py" in protocol["sources"]
    for rep, seed in enumerate(SETTINGS.seeds, 1):
        directory = output / f"rep-{rep:02d}"
        labels = [json.loads(line) for line in (directory / "labels.jsonl").read_text().splitlines()]
        assert [r["idx"] for r in labels] == list(range(388))
        assert all(r["seed"] == seed for r in labels)
        score = checkpoints.read(directory / "scores.json")
        totals = score["classification"]
        assert totals["attempts"] == 16 and totals["retries"] == 0
        assert totals["token_usage"]["total_tokens"]["total"] == 16 * 21
        assert totals["cost"]["normalized_cost"]["total"] == 16 * 1260
        assert totals["cost"]["latency_seconds"]["total"] == totals["api_seconds"]
        assert report["repetitions"][rep - 1]["classification"]["cost"] == totals["cost"]
        assert totals["classification_seconds"] >= totals["api_seconds"] >= 0
        assert score["scoring_seconds"] >= 0
        assert score["classification_accuracy"] == 1 and score["correct"] == 388
        assert [q["query_id"] for q in score["queries"]] == list(range(1, 21))
        assert all(q["precision"] == q["recall"] == q["f1"] == 1 for q in score["queries"])
        for n in range(16):
            trace = checkpoints.read(directory / f"batches/{n:02d}.json")
            (a,) = trace["attempts"]
            body = a["request"]
            assert body == mock_api[16 * (rep - 1) + n]
            assert a["response_body"] == reply(answer(body)).decode()
            assert a["reported_model"] == "snapshot-1" and a["outcome"] == "ok"
            assert a["cost"]["normalized_cost"] == 1260 and a["cost"]["model"] == "Qwen3-8B"
            assert a["cost"]["latency_seconds"] == a["latency_seconds"]
            assert body["model"] == SETTINGS.model and body["chat_template_kwargs"] == {
                "enable_thinking": False
            }
            assert body["response_format"]["json_schema"] == dict(
                name="labels", strict=True, schema=classify.SCHEMA
            )
            indices = range(25 * n, min(388, 25 * (n + 1)))
            prompt = classify.PROMPT.format(items="\n".join(f"{i}: question-{i} ?" for i in indices))
            assert body["messages"] == [{"role": "user", "content": prompt}]
            assert body["max_tokens"] == 60 * len(indices) + 200
            assert "private-test-token" not in json.dumps(trace)
    assert "usd" not in json.dumps(report).lower()
    # Reopening a finished run should never sample or time scoring again.
    assert experiment(fixture_data, output, URL, SETTINGS) == report
    assert len(mock_api) == 48


def test_cli_sensitivity_alias_and_configuration_pin(fixture_data, tmp_path, monkeypatch, mock_api):
    out = tmp_path / "study"
    args = [
        "e1",
        "--data",
        str(fixture_data),
        "--out",
        str(out),
        "--endpoint",
        URL,
        "--model",
        "strong",
        "--cost-model",
        "Qwen3-32B",
        "--cost-coefficients",
        "6",
        "23",
    ]
    monkeypatch.setattr(sys, "argv", args)
    main()
    questions = benchmark.questions(fixture_data)
    assert mock_api == [
        inference.request_body(Settings("strong"), questions[i : i + 25], seed, i // 25, 0)
        for seed in SETTINGS.seeds
        for i in range(0, 388, 25)
    ]
    cost = checkpoints.read(out / "summary.json")["aggregate"]["cost"]
    assert cost["by_model"]["Qwen3-32B"]["normalized_cost"]["total"] == 48 * (10 * 6 + 11 * 23)
    for option, value in (("Qwen3-32B", "Qwen3-8B"), ("23", "24")):
        monkeypatch.setattr(sys, "argv", [value if arg == option else arg for arg in args])
        with pytest.raises(SystemExit) as error:
            main()
        assert error.value.code == 2
    assert len(mock_api) == 48


def test_check_mode_and_wrong_data_stop_before_inference(fixture_data, monkeypatch, mock_api, tmp_path):
    monkeypatch.setattr(sys, "argv", ["e1", "--data", str(fixture_data), "--check"])
    main()
    file = fixture_data / "pairs/oolong-pairs-16384.json"
    items = checkpoints.read(file)
    items[0]["answer"] = ["(10, 20)"]
    checkpoints.save(file, items)
    with pytest.raises(ValueError, match="official"):
        experiment(fixture_data, tmp_path / "out", URL, SETTINGS)
    monkeypatch.setattr(benchmark, "PAIRS_SHA", benchmark.digest(items))
    with pytest.raises(ValueError, match="mismatch"):
        benchmark.references(fixture_data)
    assert not mock_api


def test_official_data_offline(tmp_path, mock_api):
    root = Path(__file__).resolve().parents[1] / "data"
    if not (root / "contexts/trec_coarse_16384.json").exists():
        pytest.skip("Requires the two pilot 16K data files")
    out = tmp_path / "official"
    report = experiment(root, out, URL, SETTINGS)
    assert len(mock_api) == 48
    assert all(" || " not in body["messages"][0]["content"] for body in mock_api)
    assert all(rep["failed_records"] == 0 for rep in report["repetitions"])
    users, dates, gold, targets = benchmark.references(root)
    rows = list(zip(dates, users, [""] * 388, (records.LABELS[i % 6] for i in range(388))))
    scores = checkpoints.read(out / "rep-01/scores.json")
    assert scores["correct"] == sum(row[-1] == label for row, label in zip(rows, gold))
    assert len(scores["queries"]) == 20
    for q in scores["queries"]:
        qid = q["query_id"]
        expected = brute_force_pairs(qid, rows)
        assert q["predicted_pairs"] == len(expected)
        assert q["true_positives"] == len(expected & targets[qid])


def test_resume_preserves_attempts_and_rejects_setting_changes(fixture_data, tmp_path, monkeypatch):
    out = tmp_path / "run"
    calls = []

    def post(url, body, timeout):
        calls.append(body)
        if len(calls) == 3:
            return 503, b"transport outage"
        return 200, reply(answer(body))

    monkeypatch.setattr(inference, "post", post)
    settings = replace(SETTINGS, api_retries=0)
    with pytest.raises(RuntimeError, match="incomplete"):
        experiment(fixture_data, out, URL, settings)
    assert not (out / "summary.json").exists()
    first = out / "rep-01/batches/00.json"
    before = first.read_bytes()
    for changed in (
        replace(settings, model="Qwen/Qwen3-32B"),
        replace(settings, seeds=(1, 2, 3)),
        replace(settings, temperature=0.5),
        replace(settings, disable_thinking=False),
    ):
        with pytest.raises(ValueError, match="Different protocol"):
            experiment(fixture_data, out, URL, changed)
    with pytest.raises(ValueError, match="cost configuration"):
        experiment(fixture_data, out, URL, settings, rates=CostModel("Qwen3-8B", 2, 5))
    assert len(calls) == 3
    report = experiment(fixture_data, out, URL, settings)
    assert before == first.read_bytes() and len(calls) == 49 and calls[2] == calls[3]
    attempts = checkpoints.read(out / "rep-01/batches/02.json")["attempts"]
    assert [a["reason"] for a in attempts] == ["initial", "resume"]
    assert attempts[0]["response_body"] == "transport outage"
    stats = report["repetitions"][0]["classification"]
    assert stats["attempts"] == 17 and stats["retries"] == 1
    assert attempts[0]["cost"]["missing_usage"] and attempts[0]["cost"]["normalized_cost"] is None
    assert stats["cost"]["normalized_cost"] == dict(total=None, known_sum=16 * 1260, missing_attempts=1)
    assert report["aggregate"]["cost"]["call_count"] == 49
    assert report["aggregate"]["cost"]["normalized_cost"] == dict(
        total=None, known_sum=48 * 1260, missing_attempts=1
    )
    assert experiment(fixture_data, out, URL, settings) == report and len(calls) == 49
    assert stats["token_usage"]["total_tokens"] == {
        "missing_attempts": 1,
        "known_sum": 336,
        "total": None,
    }


def test_retry_kinds_exhausted_validation_and_full_traces(fixture_data, tmp_path, monkeypatch):
    out = tmp_path / "invalid"
    long_reply = ("z" * 20000) + "END"
    responses = iter(
        [
            (429, b"backoff"),
            (200, reply(long_reply)),
            (200, reply("{}", finish="length")),
            (200, reply("malformed")),
        ]
    )

    def post(endpoint, body, timeout):
        return next(responses, (200, reply(answer(body))))

    monkeypatch.setattr(inference, "post", post)
    report = experiment(fixture_data, out, URL, SETTINGS)
    rep = report["repetitions"][0]
    stats = rep["classification"]
    assert rep["failed_records"] == 25 and rep["classification_accuracy"] == 363 / 388
    assert stats["attempts"] == 19 and stats["retries"] == 3
    assert stats["token_usage"]["total_tokens"]["known_sum"] == 18 * 21
    assert stats["cost"]["normalized_cost"] == dict(total=None, known_sum=18 * 1260, missing_attempts=1)
    assert report["aggregate"]["cost"]["normalized_cost"]["known_sum"] == 50 * 1260
    trace = checkpoints.read(out / "rep-01/batches/00.json")
    attempts = trace["attempts"]
    assert all(r["label"] is None and r["confidence"] == 0 for r in trace["rows"])
    assert [a["reason"] for a in attempts] == [
        "initial",
        "api_retry",
        "validation_retry",
        "validation_retry",
    ]
    assert attempts[0]["request"] == attempts[1]["request"]
    assert len(set(a["request"]["seed"] for a in attempts)) == 3
    assert long_reply in attempts[1]["response_body"] and "Truncated" in attempts[2]["error"]
    assert len(checkpoints.read(out / "rep-01/scores.json")["queries"]) == 20
    assert report["repetitions"][1]["failed_records"] == 0


def test_http_error_with_usage_and_cached_prompt_charged_once(fixture_data, tmp_path, monkeypatch):
    out = tmp_path / "retry"
    settings = replace(SETTINGS, model="Qwen/Qwen3-32B", api_retries=0)
    failed = dict(
        error="overloaded",
        usage=dict(prompt_tokens=100, completion_tokens=2, prompt_tokens_details=dict(cached_tokens=90)),
    )
    with monkeypatch.context() as m:
        m.setattr(inference, "post", lambda *a: (503, json.dumps(failed).encode()))
        with pytest.raises(RuntimeError, match="incomplete"):
            experiment(fixture_data, out, URL, settings)
    path = out / "rep-01/batches/00.json"
    (attempt,) = checkpoints.read(path)["attempts"]
    assert attempt["cost"]["normalized_cost"] == 15140
    report = experiment(fixture_data, out, URL, settings)
    aggregate = report["aggregate"]["cost"]
    assert aggregate["call_count"] == 49
    assert aggregate["normalized_cost"]["total"] == 15140 + 48 * 7670
    assert (
        report["repetitions"][0]["classification"]["cost"]["normalized_cost"]["total"]
        == 15140 + 16 * 7670
    )
    assert experiment(fixture_data, out, URL, settings) == report


@pytest.mark.parametrize("damage", ["duplicate", "cost"])
def test_corrupt_cost_checkpoints_are_rejected(tmp_path, damage, mock_api):
    path = tmp_path / "b.json"
    args = (path, "test", SETTINGS, URL, 101, 0, [benchmark.Question(0, "q?")])
    state = checkpoints.batch(*args)
    if damage == "duplicate":
        state["attempts"].append(state["attempts"][0])
    else:
        state["attempts"][0]["cost"]["normalized_cost"] += 1
    checkpoints.save(path, state)
    with pytest.raises(ValueError, match="Inconsistent"):
        checkpoints.batch(*args)
    assert len(mock_api) == 1


def test_reported_total_cannot_fill_missing_completion_tokens(tmp_path, monkeypatch):
    path = tmp_path / "b.json"
    response = json.loads(reply('{"items":[{"id":0,"label":"LOC","confidence":0.8}]}'))
    del response["usage"]["completion_tokens"]
    monkeypatch.setattr(inference, "post", lambda *a: (200, json.dumps(response).encode()))
    state = checkpoints.batch(path, "test", SETTINGS, URL, 101, 0, [benchmark.Question(0, "q?")])
    (attempt,) = state["attempts"]
    assert attempt["outcome"] == "ok" and attempt["usage"]["total_tokens"] == 21
    assert attempt["cost"]["missing_usage"] and attempt["cost"]["output_tokens"] is None
    assert attempt["cost"]["known_cost"] == 600 and attempt["cost"]["normalized_cost"] is None


def test_interrupt_is_durable_and_unknown_usage_is_explicit(tmp_path, monkeypatch):
    chunk = [benchmark.Question(0, "q?")]
    args = (tmp_path / "b.json", "test", SETTINGS, URL, 101, 0, chunk)

    def interrupted(*a):
        raise KeyboardInterrupt()

    with monkeypatch.context() as m:
        m.setattr(inference, "post", interrupted)
        with pytest.raises(KeyboardInterrupt):
            checkpoints.batch(*args)
    assert checkpoints.read(args[0])["attempts"][0]["outcome"] == "in_flight"
    done = checkpoints.batch(*args)
    assert [a["outcome"] for a in done["attempts"]] == ["interrupted", "ok"]
    assert [a["cost"]["normalized_cost"] for a in done["attempts"]] == [None, 1260]
    assert checkpoints.batch(*args) == done
    assert checkpoints.usage_summary(done["attempts"])["prompt_tokens"]["missing_attempts"] == 1


def test_nontransient_error_does_not_turn_into_predictions(tmp_path, monkeypatch):
    path = tmp_path / "b.json"
    monkeypatch.setattr(inference, "post", lambda *a: (400, b'{"error":"wrong model"}'))
    with pytest.raises(RuntimeError, match="HTTP 400"):
        checkpoints.batch(path, "test", SETTINGS, URL, 101, 0, [benchmark.Question(0, "q")])
    state = checkpoints.read(path)
    assert state["rows"] is None and len(state["attempts"]) == 1
    assert state["attempts"][0]["cost"]["missing_usage"]


def test_malformed_envelope_is_still_traceable(tmp_path, monkeypatch):
    raw = b'{"usage":{"total_tokens":1e400},"choices":[]}'
    monkeypatch.setattr(inference, "post", lambda *a: (200, raw))
    path = tmp_path / "b.json"
    checkpoints.batch(
        path, "test", replace(SETTINGS, retries=0), URL, 101, 0, [benchmark.Question(0, "q")]
    )
    (attempt,) = checkpoints.read(path)["attempts"]
    assert attempt["outcome"] == "invalid" and attempt["usage"] is None
    assert attempt["response_body"] == raw.decode()


@pytest.mark.parametrize(
    "text",
    [
        "[]",
        '{"items":[]}',
        '{"items":[{"id":0,"label":"LOC","confidence":1.2}]}',
        '{"items":[{"id":0,"label":"LOC","confidence":true}]}',
        '{"items":[{"id":1,"label":"LOC","confidence":1}]}',
        '{"items":[{"id":0,"label":"unknown","confidence":1}]}',
        '{"items":[{"id":0,"label":"LOC","confidence":NaN}]}',
        '{"items":[{"id":0,"label":"LOC","confidence":1,"extra":3}]}',
        '<think>...</think>{"items":[{"id":0,"label":"LOC","confidence":1}]}',
    ],
)
def test_malformed_outputs_rejected(text):
    with pytest.raises(ValueError):
        inference.parse_reply(text, [benchmark.Question(0, "q")])


def test_frozen_module_isolation_and_seeds():
    import ast
    import hashlib

    root = Path(__file__).resolve().parents[1]
    manifest = checkpoints.read(root / "HARNESS_FROZEN.json")
    assert (
        hashlib.sha256(b"".join((root / f).read_bytes() for f in manifest["files"])).hexdigest()[:12]
        == "e251412ab7f1"
    )
    for name in ("inference.py", "checkpoints.py"):
        for node in ast.walk(ast.parse((root / "e1" / name).read_text())):
            if isinstance(node, ast.Attribute):
                assert node.attr not in {"gold", "load_context", "load_official_pairs", "references"}
    with pytest.raises(ValueError):
        replace(SETTINGS, seeds=(1, 1, 2))
    with pytest.raises(ValueError):
        replace(SETTINGS, temperature=0)
    body = inference.request_body(Settings("other"), [benchmark.Question(0, "hello")], 101, 0, 0)
    assert "chat_template_kwargs" not in body
