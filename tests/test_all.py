import random, re
from datetime import date, timedelta
from pathlib import Path
import pytest
from oolong_pairs import records, queries, scorer, replay, oracle, stats
from oolong_pairs.records import LABELS
from oolong_pairs.state import LabelState, pair_stats, f1_from_counts
from tests.reference import brute_force_pairs

ROOT = Path(__file__).resolve().parents[1]


def make_rows(n, n_users, seed):
    rng = random.Random(seed)
    ids = rng.sample(range(100, 999), n_users)
    return [(date(2022, 11, 1) + timedelta(days=rng.randrange(260)), rng.choice(ids), "q ?",
             rng.choices(LABELS, [22, 23, 22, 16, 15, 6])[0]) for _ in range(n)]


def cols(rows):
    return [r[1] for r in rows], [r[0] for r in rows], [r[3] for r in rows]


# ---- scorer ---------------------------------------------------------------
def test_scorer_canonicalizes_and_scores():
    pred = scorer.parse_pairs("(5, 2)\n(2,5)\n(3, 3)\n(1, 9)")
    assert pred == {(2, 5), (1, 9)}
    assert scorer.prf(pred, {(2, 5), (7, 8)}) == (0.5, 0.5, 0.5)
    assert scorer.prf(set(), set()) == (1.0, 1.0, 1.0)
    assert scorer.prf(set(), {(1, 2)})[2] == 0.0
    assert scorer.format_pairs({(9, 10), (2, 5)}) == ["(2, 5)", "(9, 10)"]


# ---- parser and gold isolation ---------------------------------------------
def test_parser_and_gold_isolation():
    unl = "Header\nDate: Jan 06, 2023 || User: 12 || Instance: Where is Rome ?\nDate: Mar 01, 2023 || User: 7 || Instance: Who || what ?"
    labd = "Header\nDate: Jan 06, 2023 || User: 12 || Instance: Where is Rome ? || Label: location\nDate: Mar 01, 2023 || User: 7 || Instance: Who || what ? || Label: human being"
    a = records.parse_context(unl); b = records.parse_context(labd, with_labels=True)
    assert [r.gold for r in a] == [None, None] and [r.gold for r in b] == ["LOC", "HUM"]
    assert a[0].date == date(2023, 1, 6) and a[1].text == "Who || what ?"
    records.check_alignment(a, b)
    with pytest.raises(ValueError):
        records.parse_context(labd)            # labeled text must not enter the unlabeled path
    with pytest.raises(ValueError):
        records.parse_context("User: x Instance: y\nUser: z Instance: w")


def test_policy_modules_never_touch_gold():
    for name in ("replay.py", "state.py", "queries.py"):
        src = (ROOT / "oolong_pairs" / name).read_text()
        assert "oracle" not in re.sub(r'""".*?"""', "", src, flags=re.S)
        assert ".gold" not in src and "with_labels" not in src


# ---- interpreter vs independent brute force --------------------------------
@pytest.mark.parametrize("seed", range(6))
def test_interpreter_matches_brute_force_all_20(seed):
    rows = make_rows(300 + 150 * seed, 30 + 12 * seed, seed)
    u, d, l = cols(rows)
    nonempty = 0
    for qid, q in queries.QUERIES.items():
        mine = queries.answer(q, u, d, l)
        assert mine == brute_force_pairs(qid, rows), f"Q{qid}"
        assert all(x < y for x, y in mine)
        nonempty += bool(mine)
    assert nonempty >= 15                       # the fixture actually exercises the predicates


def test_date_semantics_variants_differ_where_expected():
    q = queries.QUERIES[4]                      # all HUM instances after Jan 6, 2023
    u, d, l = [1, 2], [date(2023, 1, 6), date(2023, 2, 1)], ["HUM", "LOC"]
    assert queries.answer(q, u, d, l, queries.Semantics(True, True)) == set()
    assert queries.answer(q, u, d, l, queries.Semantics(False, True)) == {(1, 2)}
    assert queries.answer(q, u, d, l, queries.Semantics(False, False)) == set()   # user 2 has no HUM


# ---- pair statistics and impact vs enumeration ------------------------------
@pytest.mark.parametrize("seed", range(4))
def test_pair_stats_and_impact_match_enumeration(seed):
    rows = make_rows(220, 28, 100 + seed)
    u, d, gold = cols(rows)
    rng = random.Random(seed)
    pred = [x if rng.random() > 0.2 else rng.choice(LABELS) for x in gold]
    for qid in (1, 4, 10, 11, 14, 16, 19, 20):
        q = queries.QUERIES[qid]
        st = LabelState(q, u, d, pred)
        P, G = queries.answer(q, u, d, pred), queries.answer(q, u, d, gold)
        ge = oracle.gold_eligibility(q, u, d, gold)
        assert pair_stats(st.elig, ge) == (len(P), len(G), len(P & G))
        assert abs(f1_from_counts(len(P), len(G), len(P & G)) - scorer.prf(P, G)[2]) < 1e-12
        for i in rng.sample(range(len(pred)), 40):
            brute = 0
            for a in LABELS:
                if a != pred[i]:
                    alt = pred[:i] + [a] + pred[i + 1:]
                    brute = max(brute, len(queries.answer(q, u, d, alt) ^ P))
            assert st.impact(i) == brute, (qid, i)


def test_incremental_state_equals_rebuild():
    rows = make_rows(250, 30, 7); u, d, gold = cols(rows)
    rng = random.Random(1); q = queries.QUERIES[16]
    lab = [rng.choice(LABELS) for _ in gold]
    st = LabelState(q, u, d, lab)
    for _ in range(200):
        i = rng.randrange(len(lab)); st.impact(rng.randrange(len(lab)))
        lab[i] = rng.choice(LABELS); st.set_label(i, lab[i])
    fresh = LabelState(q, u, d, lab)
    assert st.elig == fresh.elig and +st.cls == +fresh.cls
    assert all(st.impact(i) == fresh.impact(i) for i in range(len(lab)))


# ---- the proposal's worked example ------------------------------------------
def test_worked_example_from_proposal():
    q = queries.Query(99, queries._any("LOC"))          # illustrative query, not an official one
    u, d = [1, 2, 3, 4], [date(2023, 1, 1)] * 4
    st = LabelState(q, u, d, ["LOC", "HUM", "LOC", "LOC"])
    conf = [0.96, 0.65, 0.54, 0.91]
    assert [st.impact(i) for i in range(4)] == [2, 3, 2, 2]
    pr = [(1 - c) * st.impact(i) for i, c in enumerate(conf)]
    assert max(range(4), key=pr.__getitem__) == 1        # impact-aware picks U2 (1.05 vs 0.92)
    assert min(range(4), key=conf.__getitem__) == 2      # confidence-only picks U3


# ---- replay ------------------------------------------------------------------
def test_replay_budgets_and_endpoints():
    rows = make_rows(400, 45, 3); u, d, gold = cols(rows)
    cheap, conf, strong = oracle.simulate_classifiers(gold, 0.2, 0.05, 0.8, 0.5, seed=1)
    q = queries.QUERIES[12]; ge = oracle.gold_eligibility(q, u, d, gold)
    f_cheap = f1_from_counts(*pair_stats(LabelState(q, u, d, cheap).elig, ge))
    f_strong = f1_from_counts(*pair_stats(LabelState(q, u, d, strong).elig, ge))
    for pol in replay.POLICIES:
        c = replay.run_policy(pol, LabelState(q, u, d, cheap), conf, strong, ge)
        assert c.f1[0] == f_cheap and c.spent[0] == 0
        assert all(s <= b for s, b in zip(c.spent, c.budgets))            # never exceeds budget
        assert c.spent == sorted(c.spent)
        if pol in ("random", "confidence", "impact_fb"):
            assert c.spent[-1] == len(cheap) and abs(c.f1[-1] - f_strong) < 1e-12
    imp = replay.run_policy("impact", LabelState(q, u, d, cheap), conf, strong, ge)
    assert imp.spent[-1] <= len(cheap)


def test_simulated_confidence_hits_target_auroc():
    gold = [random.Random(0).choice(LABELS) for _ in range(20000)]
    for target in (0.5, 0.7, 0.9):
        cheap, conf, strong = oracle.simulate_classifiers(gold, 0.15, 0.05, target, 0.5, seed=2)
        err = [c != g for c, g in zip(cheap, gold)]
        assert abs(sum(err) / len(err) - 0.15) < 0.01
        assert abs(sum(s != g for s, g in zip(strong, gold)) / len(gold) - 0.05) < 0.01
        assert abs(oracle.auroc_errors(conf, err) - target) < 0.02


def test_paired_summary():
    s = stats.paired_summary([0.02, 0.03, 0.01, 0.04, 0.02, 0.05])
    assert s["wins"] == 6 and abs(s["p_signflip"] - 2 / 64) < 1e-9 and s["ci95"][0] > 0
    assert stats.paired_summary([0.1, -0.1, 0.05, -0.05])["p_signflip"] > 0.5


def test_auc_is_trapezoidal_and_differs_from_grid_mean():
    c = replay.Curve([0, 10, 100], [0, 10, 100], [0.0, 1.0, 1.0], 100)
    assert abs(c.auc(1.0) - 0.95) < 1e-12            # 0.1*0.5 + 0.9*1.0
    assert abs(c.auc(0.10) - 0.5) < 1e-12
    assert abs(c.auc(0.05) - 0.25) < 1e-12           # interpolated cut
    assert abs(c.grid_mean() - 2 / 3) < 1e-12


def test_zero_single_record_impact_is_not_a_completeness_proof():
    # Q17 role A needs EXACTLY ONE numeric value. User 1 truly has one NUM but the cheap model
    # produced three. No single correction restores eligibility, so every w_r is 0 and the impact
    # policy stops, yet correcting two records changes the answer.
    q = queries.QUERIES[17]; d = [date(2023, 1, 1)] * 5
    u = [1, 1, 1, 2, 2]
    gold = ["NUM", "HUM", "HUM", "LOC", "DESC"]
    cheap = ["NUM", "NUM", "NUM", "LOC", "DESC"]
    st = LabelState(q, u, d, cheap)
    assert [st.impact(i) for i in range(5)] == [0] * 5
    ge = oracle.gold_eligibility(q, u, d, gold)
    imp = replay.run_policy("impact", LabelState(q, u, d, cheap), [0.5] * 5, gold, ge, grid=(0.0, 1.0))
    fb = replay.run_policy("impact_fb", LabelState(q, u, d, cheap), [0.5] * 5, gold, ge, grid=(0.0, 1.0))
    assert imp.spent[-1] == 0 and imp.f1[-1] == 0.0 and fb.f1[-1] == 1.0


def test_retry_only_transient_errors_with_backoff():
    from oolong_pairs.retry import with_retry, is_transient, TransientRetriesExhausted

    class RateLimitError(Exception): status_code = 429
    class APITimeoutError(Exception): pass
    class AuthenticationError(Exception): status_code = 401
    class BadRequestError(Exception): status_code = 400
    class Http503(Exception): status_code = 503

    assert is_transient(RateLimitError()) and is_transient(APITimeoutError()) and is_transient(Http503())
    assert not is_transient(AuthenticationError()) and not is_transient(BadRequestError()) and not is_transient(ValueError())
    waits, seq = [], [RateLimitError(), APITimeoutError(), "ok"]

    def fn():
        x = seq.pop(0)
        if isinstance(x, Exception):
            raise x
        return x
    assert with_retry(fn, sleep=waits.append, rng=lambda: 0.5, log=lambda m: None) == ("ok", 2)
    assert waits == [2.0, 4.0]                                   # exponential backoff
    calls = []
    def bad():
        calls.append(1); raise AuthenticationError()
    with pytest.raises(AuthenticationError):
        with_retry(bad, sleep=waits.append, log=lambda m: None)
    assert len(calls) == 1                                       # permanent errors are not retried
    def always():
        raise Http503()
    with pytest.raises(TransientRetriesExhausted):
        with_retry(always, max_retries=3, sleep=lambda s: None, log=lambda m: None)


# ---- review fixes ------------------------------------------------------------
import importlib.util, json, subprocess, sys


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def test_gate1_cannot_pass_vacuously(tmp_path):
    run = lambda *args: subprocess.run([sys.executable, str(ROOT / "scripts" / "gate1_verify.py"), *args],
                                       capture_output=True, text=True)
    assert run("--data", str(tmp_path)).returncode == 1                        # nothing there
    (tmp_path / "pairs").mkdir(); (tmp_path / "contexts").mkdir()
    (tmp_path / "manifest.json").write_text(json.dumps({"files": {}}))
    r = run("--data", str(tmp_path)); assert r.returncode == 1 and "nothing to verify" in r.stdout   # empty but well-formed
    fx = tmp_path / "fx"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "make_synthetic.py"), "--out", str(fx), "--sizes", "150", "300"], check=True, capture_output=True)
    assert run("--data", str(fx)).returncode == 1                              # synthetic is refused by default
    r = run("--data", str(fx), "--allow-synthetic"); assert r.returncode == 0 and "NOT Gate 1" in r.stdout and "40 gold-answer sets" in r.stdout
    assert run("--data", str(fx), "--allow-synthetic", "--expect-lens", "1024", "4096").returncode == 1    # expected context missing
    # drop one question from an answer file -> must fail (manifest refreshed so the checksum is not what trips it)
    import hashlib
    f = fx / "pairs" / "oolong-pairs-1024.json"; f.write_text(json.dumps(json.loads(f.read_text())[:19]))
    man = json.loads((fx / "manifest.json").read_text())
    key = next(k for k in man["files"] if k.replace("\\", "/") == "pairs/oolong-pairs-1024.json")   # "\\" on Windows
    man["files"][key]["sha256"] = hashlib.sha256(f.read_bytes()).hexdigest()
    (fx / "manifest.json").write_text(json.dumps(man))
    r = run("--data", str(fx), "--allow-synthetic"); assert r.returncode == 1 and "1..20" in r.stdout


def test_token_usage_counts_resumed_batches_once_each():
    rr = _script("run_replay")
    row = lambda i, cid, tin: {"idx": i, "label": "LOC", "confidence": 0.9, "call_id": cid, "batch_in_tok": tin,
                               "batch_out_tok": 10, "batch_latency_s": 1.0, "attempts": 1}
    # first run wrote batch 0; a resumed run starts again at batch 0 under a different run id
    rows = {0: row(0, "aaa-0", 100), 1: row(1, "aaa-0", 100), 2: row(2, "bbb-0", 70), 3: row(3, "bbb-0", 70)}
    u = rr.token_usage(rows)
    assert (u["batches"], u["in_tok"], u["out_tok"]) == (2, 170, 20)
    with pytest.raises(SystemExit):
        rr.token_usage({0: {"idx": 0, "label": "LOC", "batch": 0}})             # old-format file is rejected, not undercounted


def test_classification_failure_is_explicit_and_never_scores_as_correct(tmp_path):
    from oolong_pairs.records import FAIL
    rr = _script("run_replay")
    f = tmp_path / "cheap.jsonl"
    f.write_text("\n".join(json.dumps(r) for r in [
        {"idx": 0, "label": None, "confidence": 0.8, "error": "x"}, {"idx": 1, "label": "LOC", "confidence": 0.7}]))
    labels, conf, _ = rr.load_labels(f, 2)
    assert labels == [FAIL, "LOC"] and conf == [0.0, 0.7]
    with pytest.raises(SystemExit):
        rr.load_labels(f, 3)                                                    # incomplete pass is refused
    # gold: user 1 asked a DESC question. A failed cheap label must not make user 1 eligible for Q3 (DESC or ABBR).
    q = queries.QUERIES[3]; u, d = [1, 2], [date(2023, 1, 1)] * 2
    gold = ["DESC", "ABBR"]; ge = oracle.gold_eligibility(q, u, d, gold)
    st = LabelState(q, u, d, [FAIL, "ABBR"])
    assert st.elig[1] == (False, False) and queries.answer(q, u, d, [FAIL, "ABBR"]) == set()
    assert st.impact(0) == 1                                                    # any real label could add the pair
    # strong FAIL: budget is spent, label unchanged; strong success: repaired
    c = replay.run_policy("confidence", LabelState(q, u, d, [FAIL, "ABBR"]), [0.0, 0.9], [FAIL, "ABBR"], ge, grid=(0.0, 1.0))
    assert c.spent == [0, 2] and c.f1 == [0.0, 0.0]
    c = replay.run_policy("confidence", LabelState(q, u, d, [FAIL, "ABBR"]), [0.0, 0.9], ["DESC", "ABBR"], ge, grid=(0.0, 1.0))
    assert c.f1 == [0.0, 1.0]


def test_classify_resume_usage_and_failure_rows(tmp_path, monkeypatch):
    """Drive scripts/classify.py with a fake API: an outage after two batches, a resume, one batch
    whose replies never validate, and one batch that validates on its second attempt."""
    fx = tmp_path / "fx"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "make_synthetic.py"), "--out", str(fx), "--sizes", "100"], check=True, capture_output=True)
    cl, rr = _script("classify"), _script("run_replay")
    state = {"calls": 0, "outage_at": 3}

    class RateLimitError(Exception): status_code = 429

    def fake_call(provider, model, prompt, max_tokens, effort=None):
        state["calls"] += 1
        if state["calls"] == state["outage_at"]:
            raise RateLimitError()
        ids = [int(l.split(":")[0]) for l in prompt.split("Questions:\n")[1].splitlines()]
        if 50 in ids:                                     # this batch never returns valid JSON
            return "not json", 100, 5, 0.1, "fake-1"
        if 75 in ids and not state.get("seen75"):         # this one fails once, then succeeds
            state["seen75"] = True
            return '{"items": []}', 100, 5, 0.1, "fake-1"
        return json.dumps({"items": [{"id": i, "label": "LOC", "confidence": 0.9} for i in ids]}), 100, 40, 0.1, "fake-1"

    monkeypatch.setattr(cl, "call", fake_call)
    monkeypatch.setattr(cl, "with_retry", lambda fn, n: (fn(), 0) if state["calls"] + 1 != state["outage_at"]
                        else (_ for _ in ()).throw(cl.TransientRetriesExhausted("down")))
    argv = ["classify.py", "--data", str(fx), "--out", str(tmp_path / "labels"), "--model", "m", "--tag", "cheap", "--lens", "1024"]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit):
        cl.main()                                         # outage on the third call
    path = tmp_path / "labels" / "cheap_1024.jsonl"
    assert len(path.read_text().splitlines()) == 50       # two complete batches saved, failed batch not written
    state["outage_at"] = -1
    cl.main()                                             # resume
    labels, conf, rows = rr.load_labels(path, 100)
    assert len({r["call_id"] for r in rows.values()}) == 4            # unique across the two invocations
    assert labels[50:75] == ["FAIL"] * 25 and conf[50] == 0.0 and labels.count("FAIL") == 25
    u = rr.token_usage(rows)
    # batches 1,2: one call each; batch 3: three failed attempts; batch 4: two attempts
    assert (u["batches"], u["api_calls"], u["in_tok"], u["failed_records"]) == (4, 7, 700, 25)
    assert u["out_tok"] == 40 + 40 + 15 + 45
