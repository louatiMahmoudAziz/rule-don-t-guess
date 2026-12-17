"""Adversarial selector tests, model accounting and isolated CLI runs."""

from dataclasses import replace
import json
from pathlib import Path
import sys

import pytest

from rdg.__main__ import main
from rdg.backends import Cached, Batch, Chat, ModelGenerator, ModelBackend
from rdg.contracts import Contract, Cost
from rdg.engine import Session
from rdg.graph import Item, Observation, Op, Graph
from rdg.routes import Plan, Rules, Route
from rdg.tasks import interpret


class Metered:
    def __init__(self):
        self.calls = []

    def reserve(self, op, size):
        return Cost(10 * size, 100 * size, 1)

    def predict(self, route, items, timeout):
        self.calls.append(route)
        label = "NUM" if route.op == Op.CLASSIFY else "LOC"
        return Batch((Observation(label, 0.7),) * len(items), self.reserve(route.op, len(items)))


def session(contract, backend=None, generator=None, **kw):
    graph = Graph(interpret("count:LOC"), [Item(f"text {i}", i) for i in range(4)])
    return Session(graph, contract, backend or Metered(), generator, **kw)


@pytest.mark.parametrize(
    "budget",
    [{"max_tokens": 39}, {"max_micros": 399}, {"max_steps": 1}, {"max_calls": 1}, {"seconds": 0}],
)
def test_completion_reserve_prevents_unaffordable_partial_run(budget):
    backend = Metered()
    result = session(Contract(4, classify_batch=2, **budget), backend).run()
    assert result.status in {"abstained", "failed"}
    assert result.output is None
    assert not backend.calls


def test_smaller_batches_selected_and_rejections_audited():
    s = session(Contract(4, batch=4, max_tokens=70))
    r = s.run()
    assert r.status == "complete" and r.verifications == 3 and r.output == "3"
    assert r.spent == Cost(70, 700, 3)
    assert s.events[1].decisions[0].rejection == "tokens limit"
    assert s.events[1].decisions[1].rejection == ""
    assert s.events[1].decisions[2].rejection == "lower rank"
    assert "tokens limit" in r.reason


def test_strict_quality_abstains_when_budget_is_insufficient():
    r = session(Contract(1, max_residual=0)).run()
    assert r.status == "abstained" and r.residual == 1 and r.output is None
    r = session(Contract(4, max_residual=0)).run()
    assert r.status == "complete" and r.residual == 0 and r.output == "4"


def test_verification_failure_preserves_value_charges_and_cannot_certify():
    class Failure(Metered):
        def predict(self, route, items, timeout):
            if route.op == Op.VERIFY:
                raise TimeoutError
            return super().predict(route, items, timeout)

    s = session(Contract(4, batch=4, max_residual=0), Failure())
    result = s.run()
    assert result.spent == Cost(80, 800, 2)
    assert result.verifications == 4
    assert result.failed_verifications == (0, 1, 2, 3)
    assert result.output is None and result.status == "abstained"
    assert s.graph.answer == 0 and s.events[-1].receipt.error == "TimeoutError"


def test_missing_label_requires_recovery():
    labels = [Observation("FAIL", 0)] * 4
    cache = Cached(labels, [Observation("LOC", 0.9)] * 4)
    assert session(Contract(0), cache).run().status == "abstained"
    assert session(Contract(4), cache).run().output == "4"


def test_deadline_expires_during_execution():
    now = [0]

    class Slow(Metered):
        def predict(self, route, items, timeout):
            assert timeout == 2
            now[0] += 3
            return super().predict(route, items, timeout)

    s = session(Contract(3, seconds=2), Slow(), clock=lambda: now[0])
    result = s.run()
    assert result.reason == "deadline" and result.spent.calls == 1
    assert result.status == "failed" and result.output is None


def test_backend_cannot_silently_exceed_reservation():
    class Over(Metered):
        def predict(self, route, items, timeout):
            return replace(super().predict(route, items, timeout), cost=Cost(41, 400, 1))

    r = session(Contract(3), Over()).run()
    assert r.status == "failed" and r.spent.tokens == 41 and r.output is None


class BadIdeas(Rules):
    def generate(self, view, timeout):
        if view.operation == Op.CLASSIFY:
            return super().generate(view)
        assert not hasattr(view, "items") and not hasattr(view, "backend")
        with pytest.raises(TypeError):
            view.scores[0] = 400
        return Plan(
            (
                Route(Op.VERIFY, (0, 0), "duplicate"),
                Route(Op.VERIFY, (4,), "missing"),
                Route(Op.VERIFY, (0, 1, 2), "over budget"),
                Route(Op.CLASSIFY, (0,), "wrong primitive"),
                Route(Op.FORMAT, (), "premature"),
                Route(Op.VERIFY, (1, 0), "valid"),
            )
        )


def test_selector_ignores_invented_routes():
    s = session(Contract(2, batch=2, max_residual=0), generator=BadIdeas())
    r = s.run()
    assert r.verifications == 2
    assert s.events[1].chosen.ids == (1, 0)
    assert all(d.rejection for d in s.events[1].decisions[:-1])
    assert r.status == "abstained"


def test_model_planner_cost_is_reserved_then_charged(monkeypatch):
    chat = Chat("http://localhost:8000/v1/chat/completions", "planner", 20, 10, 2)
    prompts = []

    def reply(self, prompt, payload, timeout):
        prompts.append(payload)
        return "[[99], [1,2]]", Cost(12, 24, 1)

    monkeypatch.setattr(Chat, "request", reply)
    low = session(Contract(2, batch=2, max_tokens=59), generator=ModelGenerator(chat))
    assert low.run().verifications == 0 and not prompts
    s = session(Contract(2, batch=2, max_tokens=72), generator=ModelGenerator(chat))
    r = s.run()
    assert r.output == "2"
    assert r.spent == Cost(72, 624, 3) and s.planning_cost == Cost(12, 24, 1)
    assert s.events[1].decisions[0].rejection
    assert set(prompts[0]["items"][0]) == {"id", "confidence", "impact"}


@pytest.mark.parametrize("response", ["invalid", "[]", "[[true]]", "{}", "[null]", "[[99]]", "[[0,0]]"])
def test_malformed_plan_is_charged_and_fails_closed(monkeypatch, response):
    chat = Chat("http://localhost:8000/v1/chat/completions", "planner", 20, 10)
    monkeypatch.setattr(Chat, "request", lambda *args: (response, Cost(9, 0, 1)))
    result = session(Contract(1), generator=ModelGenerator(chat)).run()
    assert result.status == "failed" and result.spent.tokens == 49
    assert result.output is None and result.verifications == 0


def test_live_backend_adapts_and_tracks_usage_without_network(monkeypatch):
    from io import BytesIO

    def respond(req, timeout):
        body = json.loads(req.data)
        rows = json.loads(body["messages"][1]["content"])["records"]
        probs = [0.1, 0.9] if body["model"] == "check" else [0.8, 0.2]
        answers = [{"id": r["id"], "probabilities": probs} for r in rows]
        return BytesIO(
            json.dumps(
                {
                    "choices": [{"message": {"content": json.dumps(answers)}}],
                    "usage": {"total_tokens": 10},
                }
            ).encode()
        )

    monkeypatch.setattr("urllib.request.urlopen", respond)
    cheap = Chat("http://localhost:8000/v1/chat/completions", "base", 100, 50)
    graph = Graph(interpret("count:b", labels=("a", "b")), [Item("a", 0), Item("b", 1)])
    s = Session(
        graph, Contract(1), ModelBackend(cheap, replace(cheap, model="check"), ("a", "b"), "test")
    )
    assert s.run().output == "1"
    assert s.spent == Cost(20, 0, 2)
    assert s.events[-1].receipt.observations[0].source == "check"


def test_cli_trace_contains_every_choice_and_no_answer_key(monkeypatch, tmp_path, capsys):
    trace = tmp_path / "trace.json"
    monkeypatch.setattr(sys, "argv", ["rdg", "--trace", str(trace)])
    assert main() == 0
    result = json.loads(capsys.readouterr().out)
    log = json.loads(trace.read_text())
    assert result["result"]["output"] == "(1, 2)"
    assert len(log["events"]) == 2
    assert log["events"][1]["decisions"][0]["route"]["ids"] == [0, 1, 2]
    assert "gold" not in trace.read_text()
    with pytest.raises(SystemExit):
        main()


def test_replay_cache_rejects_duplicates(tmp_path):
    (tmp_path / "cheap_8.jsonl").write_text('{"idx":0,"label":"LOC","confidence":1}\n' * 2)
    with pytest.raises(ValueError, match="duplicate"):
        Cached.from_files(tmp_path, 8, 2, ("LOC", "NUM"))


def test_runtime_has_no_evaluation_imports():
    import ast

    for source in (Path(__file__).resolve().parents[1] / "rdg").glob("*.py"):
        for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
            if isinstance(node, (ast.ImportFrom, ast.Import)):
                assert not any(
                    alias.name.split(".")[-1] in {"oracle", "replay", "replay_ext"}
                    for alias in node.names
                )
            if isinstance(node, ast.Attribute):
                assert node.attr != "gold"
