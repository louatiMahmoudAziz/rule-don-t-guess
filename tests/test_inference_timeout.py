"""Exercise Direct and CodeAct deadlines without contacting a model server."""

from dataclasses import asdict
from io import StringIO
import http.client
import json
import sys

import pytest

from baselines import runner as base
from baselines.evidence import compatible_sources, ROOT, sha, _PRE_TIMEOUT_HASHES
from e3 import calls
from e3.audit import read_attempts
from e5 import methods
from e6 import runner as panel_runner
from tests.test_baselines import response


@pytest.mark.parametrize("variant", ["direct", "codeact"])
@pytest.mark.parametrize("mode", ["deadline", "http408", "http504", "partial", "truncated"])
def test_failure_kind_and_raw_usage(tmp_path, monkeypatch, variant, mode):
    calls_seen = []
    if variant == "codeact":
        from contextlib import nullcontext

        monkeypatch.setattr(methods, "Sandbox", lambda *_: nullcontext())

    def post(port, body, timeout):
        calls_seen.append((body, timeout))
        if mode == "deadline":
            raise TimeoutError("E3 inference deadline")
        if mode in ("http408", "http504"):
            return int(mode[4:]), b'{"usage":{"prompt_tokens":12}}'
        if mode == "partial":
            raise http.client.IncompleteRead(b'{"usage":{"prompt_tokens":12,"completion_tokens":4}}')
        return response("partial answer", finish="length")

    monkeypatch.setattr(calls, "post", post)
    path = tmp_path / "q01.jsonl"
    with path.open("x") as trace:
        result, attempts = base.run_query(
            calls.Config(request_seconds=1800), variant, 1, "context", [], "question", trace
        )
    assert len(calls_seen) == len(attempts) == 1
    assert calls_seen[0][1] == 1800
    assert calls_seen[0][0]["max_tokens"] == 8192
    assert calls_seen[0][0]["seed"] == 101
    assert result["status"] == "failed"
    assert result["answer"] == ""
    kind = "inference_timeout" if mode in ("deadline", "http408", "http504") else "inference_error"
    assert result["failure_kind"] == kind
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert rows[2]["failure_kind"] == kind
    assert rows[-1]["failure_kind"] == kind
    assert attempts[0]["normalized_cost"] == (
        None if mode in ("deadline", "http408", "http504") else 3960 if mode == "partial" else 4250
    )
    assert attempts[0]["known_cost"] == (
        0
        if mode == "deadline"
        else 1680
        if mode in ("http408", "http504")
        else attempts[0]["normalized_cost"]
    )
    assert not result["usage"]["total"]["latency_seconds"]["missing_attempts"]
    assert calls.accounting(list(read_attempts(path))) == result["usage"]


def test_reasoning_failure_and_limit_distinct(monkeypatch):
    def fail(*_):
        raise ValueError("invalid tool arguments")

    monkeypatch.setattr(methods, "codeact", fail)
    result, attempted = base.run_query(calls.Config(), "codeact", 1, "", [], "", StringIO())
    assert result["failure_kind"] == "reasoning_failure"
    assert not attempted
    result, attempted = base.run_query(calls.Config(max_cost=1), "direct", 1, "", [], "", StringIO())
    assert result["status"] == "limit"
    assert result["failure_kind"] == "limit"
    assert not attempted


@pytest.mark.parametrize(
    "variant,override,expected",
    [
        ("direct", None, 1800),
        ("codeact", None, 1800),
        ("direct", 2400, 2400),
        ("codeact", 900, 900),
        ("rlm", None, 900),
        ("ours-10", None, 900),
    ],
)
def test_e5_cli_default(monkeypatch, variant, override, expected):
    argv = ["e5", "--variant", variant, "--check"]
    if override is not None:
        argv.extend(["--request-seconds", str(override)])
    monkeypatch.setattr(sys, "argv", argv)
    captured = []
    monkeypatch.setattr(
        base, "experiment", lambda name, variant, cfg, *args, **kwargs: captured.append(cfg)
    )
    base.main("E5")
    assert captured[0].request_seconds == expected
    assert captured[0].context_limit == 32768
    assert captured[0].root_output == 8192
    assert captured[0].seed == 101


@pytest.mark.parametrize("name", ["E6", "E7"])
def test_panel_default_and_historical_protocol(monkeypatch, name):
    cfg = panel_runner.config(name, "codeact")
    assert cfg.request_seconds == 1800
    assert cfg.context_limit == (40960 if name == "E6" else 32768)
    assert cfg.root_output == 8192 and cfg.seed == 101
    assert panel_runner.config(name, "rlm").request_seconds == 900
    older = panel_runner.config(name, "codeact", request_seconds=900)
    manifest = panel_runner.metadata(name, "codeact", older)
    panel_runner.validate(manifest)
    assert manifest["settings"]["request_seconds"] == 900
    assert panel_runner.config(name, "codeact", request_seconds=3600).request_seconds == 3600
    with pytest.raises(ValueError):
        panel_runner.config(name, "codeact", request_seconds=0)
    with pytest.raises(ValueError, match="only available"):
        panel_runner.config(name, "rlm", request_seconds=1800)
    settings = asdict(cfg)
    assert {k: v for k, v in asdict(older).items() if k != "request_seconds"} == {
        k: v for k, v in settings.items() if k != "request_seconds"
    }


def test_source_migration_checks_exact_historical_hashes():
    new = {path: sha(ROOT / path) for path in _PRE_TIMEOUT_HASHES}
    new["e5/diagnostic.py"] = sha(ROOT / "e5/diagnostic.py")
    old = dict(_PRE_TIMEOUT_HASHES)
    assert compatible_sources(old, new)
    assert compatible_sources(new, new)
    old["baselines/chat.py"] = "tampered"
    assert not compatible_sources(old, new)
    old = dict(_PRE_TIMEOUT_HASHES)
    old["e5/methods.py"] = "old"
    assert not compatible_sources(old, dict(new, **{"e5/methods.py": "changed"}))
