"""Cross-check incremental computation and impact against direct enumeration."""

from datetime import date
from itertools import product
import random

import pytest

from oolong_pairs import queries, records
from oolong_pairs.records import LABELS
from rdg.__main__ import demo
from rdg.backends import Cached
from rdg.contracts import Contract
from rdg.engine import Session
from rdg.graph import Graph, Item, Observation, Op, Task
from rdg.impact import estimate
from rdg.tasks import extract, interpret
from scripts.check_rdg import check
from tests.test_all import make_rows, cols
from tests.reference import brute_force_pairs


def graph_with(task, items, labels):
    graph = Graph(task, items)
    graph.apply(Op.CLASSIFY, {i: Observation(v, 0.5) for i, v in enumerate(labels)}, 0)
    return graph


def test_downstream_is_exact_and_separate_from_impact():
    items = [Item("a", 1), Item("b", 1), Item("c", 2)]
    graph = graph_with(interpret("mode"), items, ["ENTY"] * 3)
    assert graph.affected((Op.CLASSIFY, 0)) == {
        (Op.AGGREGATE, 1),
        (Op.PREDICATE, 1),
        (Op.COMBINE, 0),
        (Op.FORMAT, 0),
    }
    assert estimate(graph, Contract(1, level="I0")).scores[0] == 4
    assert graph.single_impact(0) == 0
    assert graph.render() == "ENTY"
    graph.apply(Op.VERIFY, {0: Observation("LOC", 0.95)}, 1)
    assert graph.nodes[Op.AGGREGATE, 2].revision == 1
    assert graph.nodes[Op.AGGREGATE, 1].revision == 2
    assert graph.nodes[Op.FORMAT, 0].dirty
    assert graph.nodes[Op.CLASSIFY, 0].events == [0, 1]
    assert graph.single_impact(2) == 1
    with pytest.raises(ValueError):
        graph.apply(Op.VERIFY, {0: Observation("HUM", 1)}, 2)


def test_batch_validation_is_atomic_and_rejects_lookahead():
    graph = Graph(interpret("count:HUM"), [Item("a", 0), Item("b", 1)])
    with pytest.raises(ValueError):
        graph.apply(Op.CLASSIFY, {0: Observation("ENTY", 0.7), 1: Observation("bad", 1)}, 0)
    assert graph.unclassified == {0, 1}
    with pytest.raises(ValueError):
        graph.render()
    with pytest.raises(ValueError):
        extract("Date: 2023-01-01 || User: 1 || Instance: xyz || Label: location")
    with pytest.raises(ValueError):
        Graph(graph.task, [records.Record(1, 1, date.today(), "a", "LOC")])


@pytest.mark.parametrize("spec,expected", [("count:LOC", "2"), ("mode", "LOC"), ("join:LOC", "7")])
def test_same_executor_different_graphs(spec, expected):
    items = [Item("a", 1), Item("b", 1), Item("c", 2), Item("d", 3)]
    task = interpret(spec, table={1: 7, 2: 1})
    cache = Cached(
        [Observation(x, c) for x, c in zip(["LOC", "NUM", "HUM", "LOC"], [0.9, 0.6, 0.5, 0.4])],
        [Observation(x, 1) for x in ["LOC", "NUM", "HUM", "LOC"]],
    )
    session = Session(Graph(task, items), Contract(4, batch=2, fallback=True), cache)
    assert session.run().output == expected
    assert session.verified == 4


@pytest.mark.parametrize("qid", range(1, 21))
def test_pair_counterfactual_matches_brute_force(qid):
    users, dates, labs = cols(make_rows(32, 9, qid))
    graph = graph_with(interpret(f"pairs:{qid}"), [Item("q", u, d) for u, d in zip(users, dates)], labs)

    def answer(changes):
        after = [changes.get(i, x) for i, x in enumerate(labs)]
        return brute_force_pairs(qid, [(d, u, "", v) for d, u, v in zip(dates, users, after)])

    for step in range(2):
        baseline = answer({})
        assert graph.answer.materialize() == baseline
        for i in range(0, len(labs), 4):
            assert graph.single_impact(i) == max(len(baseline ^ answer({i: v})) for v in LABELS)
        changes = {0: "ENTY", 1: "ABBR", 2: "DESC"}
        assert graph.counterfactual(changes) == len(baseline ^ answer(changes))
        if step == 0:
            graph.apply(Op.VERIFY, {i: Observation(v, 1) for i, v in changes.items()}, 1)
            for i, v in changes.items():
                labs[i] = v


def test_joint_search_finds_masked_exact_count_and_respects_cap():
    items, cache = demo()

    def run(level, cap=1296, budget=3, target=None):
        session = Session(
            Graph(interpret("pairs:11"), items),
            Contract(budget, level=level, batch=3, joint_cap=cap, max_residual=target),
            cache,
        )
        return session, session.run()

    single, s = run("I1")
    joint, j = run("I2")
    assert s.output == ""
    assert j.output == "(1, 2)"
    assert joint.events[1].chosen.ids == (0, 1, 2)
    assert single.events[1].chosen.ids != joint.events[1].chosen.ids
    _, capped = run("I2", cap=5, budget=0, target=0)
    assert capped.capped_groups == 2 and capped.residual is None
    assert capped.status == "abstained" and capped.output is None


def test_joint_impact_is_max_change_within_one_group():
    task = interpret("mode", labels=("a", "b"))
    g = graph_with(task, [Item("", 1), Item("", 1), Item("", 2)], ["a", "a", "a"])
    est = estimate(g, Contract(2, level="I2"))
    assert est.scores == {0: 0, 1: 0, 2: 0}
    assert est.joint == (((0, 1), 1),)
    assert est.residual == max(g.counterfactual({0: x, 1: y}) for x, y in product(task.labels, repeat=2))


def test_expected_and_sampled_use_explicit_distributions_and_seed():
    task = interpret("count:a", labels=("a", "b"))
    graph = Graph(task, [Item("", 1), Item("", 2)])
    graph.apply(
        Op.CLASSIFY, {0: Observation("a", 0.9, (0.9, 0.1)), 1: Observation("b", 0.6, (0.4, 0.6))}, 0
    )
    e = estimate(graph, Contract(2, level="I3", fix_rate=0.8, break_rate=0.1))
    assert e.scores == pytest.approx({0: -0.01, 1: 0.26})
    c = Contract(1, level="I4", samples=70, seed=3)
    assert estimate(graph, c) == estimate(graph, c)
    assert estimate(graph, c).scores[1] > estimate(graph, c).scores[0]
    with pytest.raises(ValueError):
        estimate(graph_with(task, graph.items, ["a", "b"]), c)
    with pytest.raises(ValueError):
        Contract(1, level="I3")


def test_generic_recompute_without_sensitivity_hooks():
    task = Task(
        "odd",
        ("a", "b"),
        lambda items, xs: xs.count("a"),
        lambda k, n: n % 2,
        lambda groups: sum(groups.values()),
        lambda a, b: abs(a - b),
    )
    g = graph_with(task, [Item("q", 9), Item("s", 9)], ["a", "b"])
    assert g.single_impact(0) == 1
    assert g.counterfactual({0: "b", 1: "a"}) == 0


def test_joint_cache_rechecks_global_effect_and_shrinks_after_unchanged_verification():
    g = graph_with(
        interpret("mode", labels=("a", "b")), [Item("", 0)] * 3 + [Item("", 1)] * 3, ["a"] * 6
    )
    assert g.joint_impact(0, 8) == ((0, 1, 2), 0)
    g.apply(Op.VERIFY, {3: Observation("b", 1)}, 1)
    assert g.joint_impact(0, 8) == ((0, 1, 2), 1)
    assert g.joint_impact(0, 4) == ((0, 1, 2), None)
    g.apply(Op.VERIFY, {0: Observation("a", 1)}, 2)
    assert g.joint_impact(0, 4) == ((1, 2), 0)


@pytest.mark.parametrize(
    "policy",
    [
        "random",
        "confidence",
        "static_stop",
        "static_fb",
        "static_only_fb",
        "dynamic_stop",
        "dynamic_fb",
        "dynamic_only_stop",
        "dynamic_only_fb",
    ],
)
def test_exact_pilot_order_and_scores(policy):
    from oolong_pairs import oracle

    users, dates, truth = cols(make_rows(128, 26, 4))
    items = [Item("", u, d) for u, d in zip(users, dates)]
    rng = random.Random(45)
    conf = [rng.choice([1, 0.9, 0.5, 0]) for _ in truth]
    initial = [rng.choice(LABELS) for _ in truth]
    strong = [rng.choice((*LABELS, "FAIL")) for _ in truth]
    q = queries.QUERIES[11]
    check(
        items, q, initial, conf, strong, oracle.gold_eligibility(q, users, dates, truth), policy, seed=91
    )
