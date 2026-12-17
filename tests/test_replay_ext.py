"""Tests for the extended replay runner (offline decomposition study)."""
import re
from pathlib import Path
import pytest
from oolong_pairs import queries, replay, replay_ext, oracle
from oolong_pairs.state import LabelState
from tests.test_all import make_rows, cols

ROOT = Path(__file__).resolve().parents[1]
GRID = (0.0, 0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 1.0)


def setup(seed, qid):
    rows = make_rows(400, 40, seed)
    u, d, gold = cols(rows)
    cheap, conf, strong = oracle.simulate_classifiers(gold, 0.2, 0.06, 0.75, 0.5, seed=seed)
    q = queries.QUERIES[qid]
    ge = oracle.gold_eligibility(q, u, d, gold)
    return (lambda: LabelState(q, u, d, cheap)), conf, strong, ge


def test_ext_module_never_touches_gold():
    src = (ROOT / "oolong_pairs" / "replay_ext.py").read_text()
    code = re.sub(r'""".*?"""', "", src, flags=re.S)
    assert "oracle" not in code and ".gold" not in code and "with_labels" not in code


@pytest.mark.parametrize("seed,qid", [(0, 1), (1, 7), (2, 11), (3, 12), (4, 15), (5, 19)])
def test_shared_policies_reproduce_replay(seed, qid):
    fresh, conf, strong, ge = setup(seed, qid)
    for ext, old in replay_ext.SAME_AS_REPLAY.items():
        a = replay_ext.run_ext(ext, fresh(), conf, strong, ge, GRID, seed=seed)
        b = replay.run_policy(old, fresh(), conf, strong, ge, GRID, seed=seed)
        assert a.f1 == b.f1 and a.spent == b.spent, (ext, old)


@pytest.mark.parametrize("seed,qid", [(0, 2), (3, 12), (6, 4)])
def test_fallback_policies_spend_exactly_the_budget(seed, qid):
    fresh, conf, strong, ge = setup(seed, qid)
    for pol in ("confidence", "static_fb", "static_only_fb", "dynamic_fb", "dynamic_only_fb"):
        c = replay_ext.run_ext(pol, fresh(), conf, strong, ge, GRID, seed=seed)
        assert c.spent == c.budgets, pol
        assert len({p.idx for p in c.picks}) == len(c.picks) == c.spent[-1]


def test_static_order_is_fixed_at_t0():
    fresh, conf, strong, ge = setup(3, 12)
    st = fresh()
    n = len(st.labels)
    w0 = [st.impact(i) for i in range(n)]
    c = replay_ext.run_ext("static_stop", fresh(), conf, strong, ge, GRID, seed=3)
    pr = [(1 - conf[i]) * w0[i] for i in range(n)]
    seq = [p.idx for p in c.picks]
    assert all(pr[i] > 0 for i in seq)
    assert len(seq) == sum(x > 0 for x in pr)                  # stops exactly when the t=0 list is exhausted
    assert all(pr[a] >= pr[b] for a, b in zip(seq, seq[1:]))   # non-increasing t=0 priority
    assert c.stopped_at == len(seq)
    assert all(p.w0 == w0[p.idx] for p in c.picks)


def test_dynamic_stop_only_picks_currently_positive_records():
    fresh, conf, strong, ge = setup(1, 7)
    c = replay_ext.run_ext("dynamic_stop", fresh(), conf, strong, ge, GRID, seed=1)
    assert all(p.w_now > 0 for p in c.picks)
