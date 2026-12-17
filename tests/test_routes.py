"""Targeted tests for the rule-based route generator proof of concept."""
import importlib.util, random, re
from datetime import date, timedelta
from pathlib import Path
import pytest
from oolong_pairs import queries, oracle, scorer, routes
from oolong_pairs.records import LABELS, FAIL
from oolong_pairs.routes import Workspace, Contract, Costs, Route, generate_routes, select, execute, run, status, OPS
from oolong_pairs.queries import construct_pairs
from oolong_pairs.state import LabelState

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("run_routes", ROOT / "scripts" / "run_routes.py")
rr = importlib.util.module_from_spec(spec); spec.loader.exec_module(rr)


def f1(ws, users, dates, gold):
    return scorer.prf(ws.pairs, construct_pairs(oracle.gold_eligibility(ws.q, users, dates, gold)))[2]


def synth(n=300, n_users=40, seed=0, cheap_err=0.2, strong_err=0.05):
    rng = random.Random(seed)
    ids = rng.sample(range(100, 999), n_users)
    users = [rng.choice(ids) for _ in range(n)]
    dates = [date(2022, 11, 1) + timedelta(days=rng.randrange(260)) for _ in range(n)]
    gold = [rng.choices(LABELS, [22, 23, 22, 16, 15, 6])[0] for _ in range(n)]
    cheap, conf, strong = oracle.simulate_classifiers(gold, cheap_err, strong_err, 0.8, 0.5, seed)
    return users, dates, ["q"] * n, gold, {"cheap": (cheap, conf), "strong": (strong, [0.99] * n)}


# ---- the toy scenario behaves as the write-up says ------------------------------------------
def test_toy_tight_budget_targets_the_two_errors_that_matter():
    q, users, dates, texts, gold, cache, _ = rr.toy()
    ws = Workspace(q, users, dates, texts)
    trace = run(ws, Contract(18.0), cache, Costs(1, 5), classify_batch=8, verify_batch=1)
    chosen = [(s.chosen.g, s.chosen.sigma) for s in trace if s.chosen]
    assert [g for g, _ in chosen] == ["ClassifyBatch", "AggregateUsers", "VerifyRecords", "AggregateUsers",
                                      "VerifyRecords", "AggregateUsers", "ConstructPairs"]
    assert [s for g, s in chosen if g == "VerifyRecords"] == [(3,), (7,)]     # not record 1, the least confident
    assert [s for g, s in chosen if g == "AggregateUsers"] == [(), (2,), (4,)]  # full once, then only the touched user
    assert ws.pairs == {(1, 2), (1, 3), (2, 3)} and f1(ws, users, dates, gold) == 1.0 and ws.spent == 18.0
    cascade = rr.cascade_labels(cache, 2)                                      # same budget, confidence order
    assert rr.fixed_plan_f1(q, users, dates, cascade, gold, queries.Semantics()) == 0.5


def test_toy_generous_budget_stops_early_and_leaves_an_irrelevant_error_alone():
    q, users, dates, texts, gold, cache, _ = rr.toy()
    ws = Workspace(q, users, dates, texts)
    trace = run(ws, Contract(100.0), cache, Costs(1, 5), classify_batch=8, verify_batch=1)
    assert status(ws) == "complete" and f1(ws, users, dates, gold) == 1.0
    assert ws.spent < 100.0 and 1 not in ws.verified          # record 1 is wrong but cannot change the answer
    assert ws.labels[1] != gold[1]
    assert any("zero single-record impact" in n for n in trace[-2].notes)


# ---- invariants of generator, controller and runtime, checked at every step -------------------
@pytest.mark.parametrize("qid,frac,seed", [(1, 0.1, 0), (4, 0.3, 1), (11, 0.1, 2), (13, 1.0, 3), (16, 0.05, 4), (19, 1.0, 5)])
def test_loop_invariants(qid, frac, seed):
    users, dates, texts, gold, cache = synth(seed=seed)
    q, costs, k = queries.QUERIES[qid], Costs(1, 10), 4
    n = len(users); contract = Contract(n + round(frac * n) * costs.strong)
    ws = Workspace(q, users, dates, texts)
    while True:
        left = contract.budget - ws.spent
        cands, notes = generate_routes(ws, contract, costs, k)
        assert len(cands) <= k and len({c.signature for c in cands}) == len(cands)
        for c in cands:
            assert c.g in OPS and c.reason and c.rule
            assert c.est_cost + max(0, len(ws.pending) - c.labels_new) * costs.cheap <= left + 1e-9   # admissible as generated
            assert c.est_cost <= dict(c.L)["max_cost"] + 1e-9
            if c.g == "VerifyRecords":
                assert ws.summaries_current and not ws.pending
                assert all(i not in ws.verified and ws.source[i] == "cheap" for i in c.sigma)
            if c.g == "ConstructPairs":
                assert ws.summaries_current and not ws.pending
            if c.g == "ClassifyBatch":
                assert all(ws.labels[i] is None for i in c.sigma)
        chosen, why = select(ws, cands, contract, costs)
        if chosen is None:
            break
        assert any(chosen is c for c in cands)                 # the controller returns a supplied route, untouched
        execute(ws, chosen, cache, costs)
        assert ws.spent <= contract.budget + 1e-9
    assert status(ws) == "complete"
    # incremental aggregation must equal a from-scratch rebuild on the final labels
    assert ws.pairs == construct_pairs(LabelState(q, users, dates, ws.labels).elig)
    assert all(ws.source[i] == "strong" or ws.labels[i] == cache["cheap"][0][i] for i in range(n))


def test_candidates_depend_on_state_and_budget():
    users, dates, texts, gold, cache = synth(seed=7)
    q, costs = queries.QUERIES[1], Costs(1, 10)
    n = len(users)
    def first(budget):
        return generate_routes(Workspace(q, users, dates, texts), Contract(budget), costs)[0]
    tight, roomy = first(n), first(20 * n)
    assert [(c.param("model"), len(c.sigma)) for c in tight] == [("cheap", 25)]            # strong alternative not affordable
    assert [(c.param("model"), len(c.sigma)) for c in roomy] == [("cheap", 25), ("strong", 25)]
    mid = first(n + 30)                                                                     # strong fits only for a smaller batch
    assert [(c.param("model"), len(c.sigma)) for c in mid] == [("cheap", 25), ("strong", 3)]
    # after classification: no budget -> no verification candidate; with budget -> one
    for budget, expect in ((n, ["ConstructPairs"]), (n + 100, ["VerifyRecords", "ConstructPairs"])):
        ws = Workspace(q, users, dates, texts); c = Contract(budget)
        while ws.pending or not ws.summaries_current:
            r, _ = select(ws, generate_routes(ws, c, costs)[0], c, costs); execute(ws, r, cache, costs)
        assert [x.g for x in generate_routes(ws, c, costs)[0]] == expect


def test_budget_too_small_is_refused_up_front_without_spending():
    users, dates, texts, gold, cache = synth(seed=8)
    ws = Workspace(queries.QUERIES[1], users, dates, texts)
    trace = run(ws, Contract(110.0), cache, Costs(1, 10))        # 300 records need at least 300
    assert ws.spent == 0.0 and len(trace) == 1 and trace[0].candidates == [] and ws.pairs is None
    assert status(ws).startswith("incomplete") and any("contract cannot be met" in n for n in trace[0].notes)
    ws = Workspace(queries.QUERIES[1], users, dates, texts)       # exactly enough for the cheap pass: completes, no verification
    run(ws, Contract(300.0), cache, Costs(1, 10))
    assert status(ws) == "complete" and ws.spent == 300.0 and ws.calls["strong"] == 0


def test_step_limit_is_respected():
    users, dates, texts, gold, cache = synth(seed=9)
    ws = Workspace(queries.QUERIES[1], users, dates, texts)
    run(ws, Contract(10 ** 6, max_steps=5), cache, Costs(1, 10))
    assert ws.steps == 5 and ws.pairs is None


def test_controller_is_a_contract_check_only():
    users, dates, texts, gold, cache = synth(seed=10)
    ws = Workspace(queries.QUERIES[1], users, dates, texts); costs = Costs(1, 10)
    c = Contract(len(users) + 5.0)
    too_big = Route("ClassifyBatch", tuple(range(25)), (("model", "strong"),), (("max_cost", 250.0),), 250.0, "X", "x", labels_new=25)
    ok = Route("ClassifyBatch", tuple(range(25)), (("model", "cheap"),), (("max_cost", 25.0),), 25.0, "X", "x", labels_new=25)
    chosen, why = select(ws, [too_big, ok], c, costs)
    assert chosen is ok and "rejected" in why
    assert select(ws, [too_big], c, costs)[0] is None and select(ws, [], c, costs)[0] is None
    src = (ROOT / "oolong_pairs" / "routes.py").read_text()
    body = src[src.index("def select("):src.index("# ================================ the runtime")]
    assert not re.search(r"ClassifyBatch|VerifyRecords|AggregateUsers|ConstructPairs|\.g\b", body.split('"""')[2])


def test_failed_verification_spends_budget_and_changes_nothing():
    q, users, dates, texts, gold, cache, _ = rr.toy()
    cache = {"cheap": cache["cheap"], "strong": ([FAIL] * 8, [0.0] * 8)}
    ws = Workspace(q, users, dates, texts)
    run(ws, Contract(18.0), cache, Costs(1, 5), classify_batch=8, verify_batch=1)
    assert ws.labels == cache["cheap"][0] and ws.calls["strong"] == 2 and ws.spent == 18.0 and status(ws) == "complete"


def test_routes_module_never_reads_gold():
    src = (ROOT / "oolong_pairs" / "routes.py").read_text()
    code = re.sub(r'""".*?"""', "", src, flags=re.S)
    assert "oracle" not in code and ".gold" not in code and "with_labels" not in code
