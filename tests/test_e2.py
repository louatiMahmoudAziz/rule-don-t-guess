"""Paired E2 execution with an independent simulated planner. No endpoint or GPU."""

from dataclasses import replace
from io import StringIO
import json
import sys

import pytest

from baselines import runner as base
from baselines.chat import Chat
from baselines.evidence import events, sha
from e1 import benchmark
from e2 import routes, runner
from e2.__main__ import main
from e3 import calls
from e3.calls import Config, Limit
from oolong_pairs import routes as engine
from reporting.compare import compare
from tests import test_e1 as fixtures
from tests.test_baselines import response

fixture_data = fixtures.fixture_data


def simulated_plan(view):
    op = view["legal_operations"][0]
    # Choose the last IDs in the unranked pool irrespective of rule scores.
    ids = [r[0] for r in view["eligible"][-view["max_batch"] :]] if op == "VerifyRecords" else []
    return json.dumps(dict(operation=op, ids=ids))


@pytest.fixture
def setup(fixture_data, tmp_path, monkeypatch):
    requests = []

    def respond(port, body, timeout):
        requests.append(body)
        assert "|| Label:" not in str(body)
        prompt = body["messages"][0]["content"]
        if prompt.startswith(routes.PROMPT):
            assert body["model"] == "Qwen3-32B" and body["response_format"] == routes.FORMAT
            assert "question-" not in prompt
            return response(simulated_plan(json.loads(prompt[len(routes.PROMPT) :])))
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
        return response(fixtures.answer(body, offset=int(body["model"] == "Qwen3-4B")))

    monkeypatch.setattr(calls, "post", respond)
    cache = tmp_path / "cheap"
    base.experiment("E5", "cheap-cache", Config(root="Qwen3-4B"), fixture_data, cache)
    assert len(requests) == 16
    requests.clear()
    return cache, requests


def test_two_paired_reps_complete_journals_and_shared_charges(
    fixture_data, setup, tmp_path, monkeypatch
):
    cache, requests = setup
    out = tmp_path / "paired"
    digest = sha(cache / "shared.jsonl")
    original = benchmark.references

    def after_inference(data):
        assert len(list(out.glob("rep-*/q*/*.jsonl"))) == 120
        return original(data)

    monkeypatch.setattr(benchmark, "references", after_inference)
    result = runner.experiment(Config(), fixture_data, out, cache)
    assert not result["failures"], result["pairs"][0]
    assert len(result["runs"]) == 4 and len(result["pairs"]) == 40
    assert result["by_stage"]["interpret"]["call_count"] == 40
    assert result["cache_usage"]["total"]["call_count"] == 16
    assert result["new_usage"]["total"]["call_count"] == len(requests)
    assert result["usage"]["total"]["normalized_cost"]["total"] == 16 * 490 + len(requests) * 4250
    assert sha(out / "shared.jsonl") == digest == sha(cache / "shared.jsonl")
    assert all(r["coverage"] == 20 for r in result["runs"])
    assert all(p["llm"]["verified"] == 38 and p["rule"]["verified"] <= 38 for p in result["pairs"])
    for a, b in zip(result["pairs"][:20], result["pairs"][20:], strict=True):
        assert a["query_id"] == b["query_id"] and a["pair_seed"] != b["pair_seed"]
        assert a["order"] == b["order"][::-1]
    assert all(
        r["by_stage"]["plan"]["call_count"] == 0 for r in result["runs"] if r["variant"] == "rule"
    )
    assert all(r["by_stage"]["plan"]["call_count"] > 0 for r in result["runs"] if r["variant"] == "llm")
    traces = [list(events(out / "rep-01/q01" / (arm + ".jsonl"))) for arm in runner.ARMS]
    assert traces[0][0]["reserved"] == traces[1][0]["reserved"]
    predicates = [
        next(e["predicate"] for e in trace if e["event"] == "initial_state") for trace in traces
    ]
    assert predicates[0] == predicates[1]
    scopes = []
    for trace in traces:
        admitted = [e["candidate"] for e in trace if e["event"] == "admission"]
        assert set(e["g"] for e in admitted) == set(engine.OPS)
        scopes.append([e["sigma"] for e in admitted if e["g"] == "VerifyRecords"])
        assert sum(map(len, scopes[-1])) == len(set(i for batch in scopes[-1] for i in batch))
    assert scopes[1][0] == list(range(383, 388)) and scopes[0] != scopes[1]
    verifier_seeds = [
        next(e["body"]["seed"] for e in trace if e["event"] == "request" and e["stage"] == "verify")
        for trace in traces
    ]
    assert verifier_seeds[0] == verifier_seeds[1]
    table = compare([out], tmp_path / "table", data=fixture_data)
    assert len(table["runs"]) == 4
    with pytest.raises(FileExistsError):
        runner.experiment(Config(), fixture_data, out, cache)
    with (out / "rep-01/q01/llm.jsonl").open("a") as f:
        f.write("{}\n")
    with pytest.raises(ValueError):
        compare([out], tmp_path / "changed")


@pytest.mark.parametrize(
    "proposal",
    [
        dict(operation="VerifyRecords", ids=[3, 3]),
        dict(operation="VerifyRecords", ids=[-1]),
        dict(operation="VerifyRecords", ids=[True]),
        dict(operation="VerifyRecords", ids=[1, 2, 3]),
        dict(operation="VerifyRecords", ids=[]),
        dict(operation="ConstructPairs", ids=[1]),
        dict(operation="ConstructPairs", ids=[], model="free"),
        dict(operation="AggregateUsers", ids=[]),
        dict(operation="ClassifyBatch", ids=[]),
        dict(operation="invent", ids=[]),
        None,
    ],
)
def test_untrusted_route_rejected(proposal):
    view = dict(
        legal_operations=["VerifyRecords", "ConstructPairs"], eligible=[[1], [2], [3]], max_batch=2
    )
    with pytest.raises(ValueError):
        routes.materialize(proposal, view, engine.Costs())


def test_no_rule_fallback_or_hidden_retry(tmp_path, fixture_data, setup, monkeypatch):
    cache, _ = setup
    real = calls.post

    def broken(port, body, timeout):
        if body["messages"][0]["content"].startswith(routes.PROMPT):
            return response('{"operation":"ConstructPairs","ids":[]}', usage=False)
        return real(port, body, timeout)

    monkeypatch.setattr(calls, "post", broken)
    _, records, questions = base.inputs(fixture_data)
    rows, _ = runner.read_cache(cache, json.loads((cache / "cache.json").read_bytes()))
    pair = next(runner.schedule(runner.Design()))
    runner.run_pair(tmp_path, pair, Config(), records, rows, questions[1], 1, (0, 0, 0))
    folder = runner.folder(tmp_path, pair)
    llm = list(events(folder / "llm.jsonl"))
    assert llm[-1]["status"] == "failed" and llm[-1]["answer"] == ""
    assert llm[-1]["usage"]["total"]["normalized_cost"]["total"] is None
    assert len([e for e in llm if e["event"] == "request"]) == 1
    assert not any(e["event"] == "effect" for e in llm)
    assert list(events(folder / "rule.jsonl"))[-1]["status"] == "submitted"


def test_cost_reservation_includes_planning_and_retries(monkeypatch):
    replies = iter([(503, b"{}"), response('{"operation":"ConstructPairs","ids":[]}')])
    monkeypatch.setattr(calls, "post", lambda *_: next(replies))
    monkeypatch.setattr(calls.time, "sleep", lambda *_: None)
    chat = runner.session(Config(max_calls=4, retries=1), StringIO(), (2, 30, 8500))
    routes.llm(chat, {})
    assert chat.tokens == 30 + 32768 + 15
    assert [r["retry"] for r in chat.records] == [0, 1]
    with pytest.raises(Limit):
        routes.llm(chat, {})
    assert chat.records[0]["missing_usage"]
    low = Chat(Config(max_cost=1), StringIO())
    with pytest.raises(Limit):
        routes.llm(low, {})
    assert not low.records


def test_failure_of_interpretation_is_paired(fixture_data, setup, tmp_path, monkeypatch):
    cache, _ = setup
    monkeypatch.setattr(calls, "post", lambda *_: response("no spec"))
    result = runner.experiment(Config(), fixture_data, tmp_path / "bad", cache)
    assert result["failures"] == 80 and result["mean_rule_minus_llm_f1"] == 0
    assert result["new_usage"]["total"]["call_count"] == 80
    assert all(r["macro"]["f1"] == 0 for r in result["runs"])


def test_reject_mismatch_preflight_and_guard(setup, fixture_data, tmp_path, monkeypatch):
    cache, requests = setup
    with pytest.raises(ValueError):
        runner.Design((2, 2))
    runner.experiment(Config(), fixture_data, None, cache, check=True)
    with pytest.raises(ValueError):
        runner.experiment(replace(Config(), max_calls=16), fixture_data, None, cache, check=True)
    with (cache / "shared.jsonl").open("a") as f:
        f.write("\n")
    with pytest.raises(ValueError):
        runner.experiment(Config(), fixture_data, tmp_path / "never", cache)
    assert not requests
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    monkeypatch.setattr(sys, "argv", ["e2", "--cache", str(cache), "--out", str(tmp_path / "never")])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2 and not (tmp_path / "never").exists()
