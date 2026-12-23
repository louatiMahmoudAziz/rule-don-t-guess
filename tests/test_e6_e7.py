"""Synthetic inference only. Keep E5 immutable while scoring matched panels at two lengths."""

from contextlib import nullcontext
from datetime import date
import json
from pathlib import Path
from statistics import stdev
import sys

import pytest

from baselines import runner as base
from baselines.evidence import events, sha
from e0.protocol import load
from e1 import benchmark
from e3 import calls
from e5 import methods
from e6 import panel, runner
from oolong_pairs import records, scorer
from reporting.compare import compare
from tests import test_baselines as cases
from tests.reference import brute_force_pairs

fixture_data = cases.fixture_data
api = cases.api


@pytest.fixture
def both(fixture_data, monkeypatch):
    rows = [(date(2023, 1, 6), 9200 + i % 18, f"large-{i} ?", records.LABELS[i % 6]) for i in range(787)]
    plain = [f"Date: {d} || User: {u} || Instance: {text}" for d, u, text, _ in rows]
    ctx = dict(
        context_len=32768,
        context_window_id=0,
        text="\n".join(plain),
        text_with_labels="\n".join(f"{line} || Label: {r[3]}" for line, r in zip(plain, rows)),
    )
    items = [
        dict(
            id=str(q),
            question=f"unseen-query-{q}",
            answer=scorer.format_pairs(brute_force_pairs(q, rows)),
        )
        for q in range(1, 21)
    ]
    (fixture_data / "contexts/trec_coarse_32768.json").write_text(json.dumps(ctx))
    (fixture_data / "pairs/oolong-pairs-32768.json").write_text(json.dumps(items))
    monkeypatch.setattr(panel, "CONTEXT_SHA", benchmark.digest(ctx))
    monkeypatch.setattr(panel, "PAIRS_SHA", benchmark.digest(items))
    return fixture_data


def test_selection_and_reference_contract():
    assert panel.IDS == (1, 4, 8, 10, 11, 20)
    assert panel.selection()["selected"] == {
        "symmetric": [1, 8],
        "symmetric_date": [4, 10],
        "asymmetric": [11, 20],
    }
    assert (panel.COUNT, panel.WINDOW, panel.LENGTH) == (787, 0, 32768)
    assert runner.schedule("E6") == [dict(repetition=1, seed=101)]
    assert runner.schedule("E7") == [dict(repetition=2, seed=202), dict(repetition=3, seed=303)]
    assert runner.config("E7", "rlm") == calls.preset("relaxed")
    for name, variants in runner.VARIANTS.items():
        for v in variants:
            cfg = runner.config(name, v)
            assert cfg.context_limit == (40960 if (name, v) == ("E6", "codeact") else 32768)
            assert cfg.root_output == 8192
            with pytest.raises(ValueError, match="window"):
                runner.config(name, v, context_limit=73728 - cfg.context_limit)
    with pytest.raises(ValueError, match="condition"):
        runner.config("E7", "cheap-only")


def test_original_data_if_available():
    root = Path("data")
    if not (root / "contexts/trec_coarse_32768.json").exists():
        pytest.skip("Full benchmark archive unavailable")
    _, rows, questions = panel.inputs(root, "E6")
    assert len(rows) == 787 and all(r.gold is None for r in rows)
    assert questions == panel.inputs(root, "E7")[2]
    assert len(panel.references(root)[1]) == 20


def run(name, variant, data, path, **kwargs):
    return runner.experiment(name, variant, runner.config(name, variant), data, path, **kwargs)


def test_both_pipelines_and_verification_share_one_pass(tmp_path, both, api):
    cheap = tmp_path / "cheap-only"
    paths = []
    for v in (*runner.PASSES, *runner.OURS):
        out = tmp_path / v
        before = len(api)
        report = run("E6", v, both, out, cache=cheap if v in runner.OURS else None)
        paths.append(out)
        (rep,) = report["repetitions"]
        assert [q["query_id"] for q in rep["queries"]] == list(panel.IDS)
        assert report["failures"] == report["failed_records"] == 0
        assert report["classification_accuracy"] == 1
        assert report["shared_usage"]["total"]["call_count"] == 32
        assert report["new_usage"]["total"]["call_count"] == len(api) - before
        if v in runner.OURS:
            assert all(
                q["details"]["max_verified"] == (78 if v == "ours-10" else 787) for q in rep["queries"]
            )
            assert report["usage"]["total"]["call_count"] == len(api) - before + 32
            assert sha(out / "shared.jsonl") == sha(cheap / "shared.jsonl")
        else:
            assert len(api) - before == 32
            assert rep["mean_f1"] == 1
            price = 490 if v == "cheap-only" else 4250
            assert report["usage"]["total"]["normalized_cost"]["total"] == 32 * price
    rows = compare(paths, tmp_path / "compare", data=both)["runs"]
    assert all(r["audit_four"] is None and r["context_length"] == 32768 for r in rows)
    assert rows[0]["cache_sha256"] == rows[-1]["cache_sha256"]
    assert rows[0]["queries"][0]["marginal"]["call_count"] == 0
    assert rows[0]["queries"][0]["standalone"]["call_count"] == 32
    run("E6", "cheap-only", both, tmp_path / "another")
    with pytest.raises(ValueError, match="same classification"):
        compare([tmp_path / "another", paths[-1]], tmp_path / "different")
    with pytest.raises(ValueError, match="Incompatible"):
        run("E6", "ours-10", both, tmp_path / "bad", cache=tmp_path / "strong-only")
    with (cheap / "shared.jsonl").open("a") as f:
        f.write("\n")
    with pytest.raises(ValueError, match="modified"):
        run("E6", "ours-10", both, tmp_path / "bad", cache=cheap)
    with pytest.raises(ValueError, match="Modified"):
        compare([cheap], tmp_path / "bad")


def fake_codeact(monkeypatch):
    def sandbox(client, context):
        assert context == ""
        return nullcontext()

    monkeypatch.setattr(methods, "Sandbox", sandbox)


def test_codeact_mixed_report_and_variability(tmp_path, both, monkeypatch):
    fake_codeact(monkeypatch)
    prompts = []

    def post(port, body, timeout):
        assert body["tools"] == methods.TOOLS and body["max_tokens"] == 8192
        assert "|| Label:" not in str(body)
        prompts.append(body)
        if body["seed"] == 303:
            return 400, b'{"error":"window"}'
        return cases.response("no pairs" if body["seed"] == 202 else "(9001,9002)")

    monkeypatch.setattr(calls, "post", post)
    prior, large, more = (tmp_path / f"e{i}" for i in (5, 6, 7))
    base.experiment(
        "E5", "codeact", calls.Config(iterations=20, repl_seconds=120, request_seconds=1800), both, prior
    )
    original = {p: sha(p) for p in prior.iterdir()}
    run("E6", "codeact", both, large)
    assert load(large / "protocol.json")["window_deviation"]["current"] == 40960
    report = run("E7", "codeact", both, more)
    assert [b["seed"] for b in prompts] == [101] * 26 + [202] * 6 + [303] * 6
    assert [p.name for p in sorted(more.glob("rep-*"))] == ["rep-02", "rep-03"]
    assert report["failures"] == 6
    assert report["usage"]["total"]["normalized_cost"]["total"] is None
    assert report["usage"]["total"]["normalized_cost"]["missing_attempts"] == 6
    limited = compare([more], tmp_path / "provisional")
    stats = limited["variability"][0]
    assert stats["provisional"] and stats["n"] == 2 and stats["f1_seed_101"] is None
    out = tmp_path / "mixed"
    combined = compare([large, more, prior], out, data=both)
    assert [r["coverage"] for r in combined["runs"]] == [6, 6, 6, 20]
    assert [r["seed"] for r in combined["runs"]] == [101, 202, 303, 101]
    stats = combined["variability"]
    assert len(stats) == 7 and stats[0]["failures"] == 6
    macro = stats[0]
    assert macro["n"] == 3 and not macro["provisional"]
    assert macro["f1_seed_101"] == combined["runs"][-1]["panel"]["f1"]
    assert macro["f1_seed_303"] == 0
    assert macro["sample_sd_f1"] == pytest.approx(stdev([macro["f1_seed_101"], macro["f1_seed_202"], 0]))
    assert macro["sample_sd_f1"] > 0
    assert "codeact-40960" in (out / "report.md").read_text(encoding="utf8")
    assert len((out / "variability.csv").read_text().splitlines()) == 8
    assert original == {p: sha(p) for p in prior.iterdir()}
    protocol = load(prior / "protocol.json")
    protocol["settings"]["iterations"] = 19
    (prior / "protocol.json").write_text(json.dumps(protocol))
    with pytest.raises(ValueError, match="Incompatible E5"):
        compare([prior, more], tmp_path / "bad")
    with pytest.raises(FileExistsError):
        run("E7", "codeact", both, more)


def test_rlm_recursive_accounting_and_tampering(tmp_path, both, api, monkeypatch):
    pytest.importorskip("rlm")
    from e3 import controller

    def fake(cfg, context, question, trace):
        calls.emit(trace, "task", context=context, question=question)
        client = calls.Calls(cfg, trace)
        client.completion([dict(role="user", content=question)])
        client.recursive("subtask")
        result = dict(
            status="fallback",
            answer="(9001,9002)",
            method="iteration_fallback",
            latency_seconds=1,
            usage=calls.accounting(client.records),
        )
        calls.emit(trace, "query_end", **result)
        return result, client.records

    monkeypatch.setattr(controller, "run_query", fake)
    prior, large, more = (tmp_path / f"e{i}" for i in (5, 6, 7))
    base.experiment("E5", "rlm", calls.Config(), both, prior)
    run("E6", "rlm", both, large)
    run("E7", "rlm", both, more)
    assert len(api) == 2 * (20 + 6 + 12)
    combined = compare([prior, large, more], tmp_path / "tables", data=both)
    assert combined["variability"][0]["fallbacks"] == 18
    for r in combined["runs"][1:]:
        assert r["usage"]["by_role"]["recursive"]["call_count"] == 6
        assert r["usage"]["total"]["normalized_cost"]["total"] == 6 * (4250 + 490)
    path = more / "rep-03/q01.jsonl"
    journal = list(events(path))
    request = next(e for e in journal if e["event"] == "request")
    assert request["body"]["seed"] == 303
    request["body"]["seed"] = 202
    path.write_text("".join(json.dumps(e) + "\n" for e in journal))
    summary = load(more / "summary.json")
    summary["traces"] = runner.hashes(more)
    (more / "summary.json").write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="seed"):
        compare([more], tmp_path / "bad")


def test_login_guard_and_probe(tmp_path, monkeypatch, both, api):
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    arg = ["e6", "--variant", "codeact", "--data", str(both), "--out", str(tmp_path / "live")]
    monkeypatch.setattr(sys, "argv", arg)
    with pytest.raises(SystemExit):
        runner.main("E6")
    monkeypatch.setenv("E3_ROOT_PATH", str(tmp_path))
    monkeypatch.setattr(sys, "argv", arg + ["--probe"])
    checked = []
    monkeypatch.setattr(runner, "probe", checked.append)
    (tmp_path / "config.json").write_text('{"max_position_embeddings":32768}')
    with pytest.raises(SystemExit):
        runner.main("E6")
    (tmp_path / "config.json").write_text('{"max_position_embeddings":40960}')
    runner.main("E6")
    assert checked == [runner.config("E6", "codeact")]
    assert not api and not (tmp_path / "live").exists()
