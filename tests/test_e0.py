"""No torch, vLLM, GPU, network or OOLONG data is used here."""

from __future__ import annotations

from collections import Counter
from io import StringIO
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace as Obj

import pytest

from e0 import analysis, protocol, worker
from e0.__main__ import run
from e0.protocol import MODELS, digest, load, prompt, schedule, write_new
from e0.reprice import reprice
from inference_cost import DEFAULT_COEFFICIENTS


def test_fixed_schedule_and_matched_synthetic_inputs():
    cases = list(schedule())
    assert cases == list(schedule()) and len(cases) == 72
    warmup, trials = cases[:12], cases[12:]
    assert all(c["warmup"] for c in warmup) and not any(c["warmup"] for c in trials)
    counts = Counter((c["requested_input"], c["requested_output"]) for c in trials)
    assert counts == {(i, o): 5 for i in (256, 1024, 4096) for o in (1, 64, 256, 512)}
    assert len({(c["requested_input"], c["requested_output"], c["repetition"]) for c in trials}) == 60
    assert list(counts) != sorted(counts)
    for case in trials:
        ids = prompt(case)
        assert len(ids) == case["requested_input"] and 1000 <= min(ids) <= max(ids) < 120000
        assert ids == prompt(dict(case, requested_output=1))
        assert ids != prompt(dict(case, repetition=0))


class FakeLLM:
    def __init__(self, bad=None):
        self.bad = bad

    def generate(self, prompts, params, use_tqdm):
        (request,) = prompts
        assert set(request) == {"prompt_token_ids"} and use_tqdm is False
        assert params.min_tokens == params.max_tokens and params.ignore_eos
        assert params.n == 1 and params.temperature == 0 and not params.detokenize
        ids = request["prompt_token_ids"]
        if self.bad == "wrong_ids":
            ids[0] += 1
        if self.bad == "raise":
            raise RuntimeError("fake generation error")
        length = params.max_tokens - int(self.bad == "short")
        return [
            Obj(
                prompt_token_ids=ids,
                num_cached_tokens=int(self.bad == "cache"),
                finished=True,
                outputs=[Obj(token_ids=[1] * length, finish_reason="length")],
            )
        ]


@pytest.mark.parametrize("bad", ["wrong_ids", "short", "cache", "raise"])
def test_failures_persist_and_stop(bad):
    stream = StringIO()
    with pytest.raises((ValueError, RuntimeError)):
        worker.measure(FakeLLM(bad), Obj, lambda: None, stream)
    row = json.loads(stream.getvalue())
    assert row["status"] == "failed" and row["error"] and row["warmup"]
    if bad == "short":
        assert row["output_tokens"] == 0 and row["requested_output"] == 1


def test_compute_node_hardware_and_engine_guards(tmp_path, monkeypatch):
    monkeypatch.delenv("SLURMD_NODENAME", raising=False)
    with pytest.raises(RuntimeError, match="Slurm"):
        run(tmp_path / "not-created", {})
    assert not (tmp_path / "not-created").exists()
    props = Obj(name="NVIDIA H100 NVL", uuid="A")
    torch = Obj(
        cuda=Obj(
            device_count=lambda: 1, get_device_properties=lambda i: props, is_bf16_supported=lambda: True
        )
    )
    assert worker.device(torch, "A")["uuid"] == "A"
    with pytest.raises(RuntimeError, match="GPU changed"):
        worker.device(torch, "B")
    props.name = "Other"
    with pytest.raises(RuntimeError, match="H100"):
        worker.device(torch, None)
    torch.cuda.device_count = lambda: 2
    with pytest.raises(RuntimeError, match="Exactly one"):
        worker.device(torch, None)
    config = Obj(
        model_config=Obj(dtype="torch.bfloat16", max_model_len=8192, quantization=None),
        cache_config=Obj(enable_prefix_caching=False),
        scheduler_config=Obj(max_num_seqs=1),
        parallel_config=Obj(tensor_parallel_size=1),
    )
    llm = Obj(llm_engine=Obj(vllm_config=config))
    assert worker.validate_engine(llm)["dtype"] == "bfloat16"
    config.cache_config.enable_prefix_caching = True
    with pytest.raises(RuntimeError, match="Incompatible"):
        worker.validate_engine(llm)


@pytest.fixture
def model_paths(tmp_path, monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    monkeypatch.setenv("SLURMD_NODENAME", "fake")
    paths = {}
    for model, (width, layers) in MODELS.items():
        path = tmp_path / model
        path.mkdir()
        write_new(
            path / "config.json",
            dict(model_type="qwen3", hidden_size=width, num_hidden_layers=layers, vocab_size=151936),
        )
        (path / "model.safetensors").write_bytes(model.encode())
        paths[model] = path
    return paths


def test_checkpoint_fingerprints(model_paths):
    path = model_paths["Qwen3-8B"]
    metadata = path / ".cache/huggingface/download/config.json.metadata"
    metadata.parent.mkdir(parents=True)
    metadata.write_text("a" * 40 + "\n")
    first = worker.checkpoint(path, "Qwen3-8B")
    assert first["hub_revisions"] == ["a" * 40]
    (path / "model.safetensors").write_bytes(b"other")
    assert worker.checkpoint(path, "Qwen3-8B")["content_sha256"] != first["content_sha256"]
    with pytest.raises(ValueError, match="dense"):
        worker.checkpoint(path, "Qwen3-32B")


def test_worker_uses_pinned_local_engine(tmp_path, model_paths, monkeypatch):
    out = tmp_path / "job"
    model = "Qwen3-4B"
    (out / model).mkdir(parents=True)
    write_new(
        out / "run.json",
        dict(settings=protocol.settings(), job_id="123", paths={model: str(model_paths[model])}),
    )
    monkeypatch.setattr(worker.importlib.metadata, "version", lambda package: "0.23.0")
    with pytest.raises(RuntimeError, match="0.24.0"):
        worker.run(out, model, None)
    monkeypatch.setattr(worker.importlib.metadata, "version", lambda package: "0.24.0")
    monkeypatch.setattr(worker, "software", lambda torch: {"vllm": "0.24.0"})
    monkeypatch.setattr(worker, "device", lambda torch, uuid: {"uuid": "mock"})
    monkeypatch.setattr(worker, "validate_engine", lambda engine: protocol.ENGINE)
    monkeypatch.setattr(worker.os, "environ", dict(os.environ))

    def engine(**options):
        assert options == dict(model=str(model_paths[model]), **protocol.ENGINE)
        assert options["max_num_seqs"] == 1 and options["dtype"] == "bfloat16"
        assert options["max_model_len"] == 8192 and not options["enable_prefix_caching"]
        assert options["skip_tokenizer_init"] and options["tensor_parallel_size"] == 1
        assert (
            os.environ["HF_HUB_OFFLINE"] == "1" and os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] == "0"
        )
        return FakeLLM()

    monkeypatch.setitem(sys.modules, "torch", Obj(cuda=Obj(synchronize=lambda: None)))
    monkeypatch.setitem(sys.modules, "vllm", Obj(LLM=engine, SamplingParams=Obj))
    worker.run(out, model, None)
    assert len(analysis.measurements(out / model)) == 60


def test_worker_failure_stops_sequence(tmp_path, model_paths, monkeypatch):
    out = tmp_path / "failed"

    def fail(cmd, check):
        raise subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr(subprocess, "run", fail)
    with pytest.raises(subprocess.CalledProcessError):
        run(out, model_paths)
    assert load(out / "failure.json")["model"] == "Qwen3-4B"
    assert not (out / "report.json").exists()
    with pytest.raises(FileExistsError):
        run(out, model_paths)


@pytest.fixture
def synthetic_run(tmp_path, model_paths, monkeypatch):
    out = tmp_path / "calibration"
    launched = []

    def fake_process(cmd, check):
        assert check and cmd[1:3] == ["-m", "e0.worker"]
        model = cmd[cmd.index("--model") + 1]
        if launched:
            assert cmd[-2:] == ["--gpu-uuid", "GPU-123"]
        launched.append(model)
        folder = out / model
        folder.mkdir()
        write_new(
            folder / "metadata.json",
            dict(
                model=model,
                job_id="123",
                hostname="fake",
                software={"vllm": "0.24.0"},
                gpu=dict(uuid="GPU-123", name="NVIDIA H100 NVL"),
                checkpoint=worker.checkpoint(model_paths[model], model),
            ),
        )
        write_new(folder / "effective.json", protocol.ENGINE)
        ticks = []
        for case in schedule():
            # Artificial durations. Deliberately huge warm-ups must be ignored.
            time_ns = (
                10**12
                if case["warmup"]
                else (
                    1_000_000
                    + len(launched) * 1000 * case["requested_input"]
                    + (len(launched) + 1) * 7000 * case["requested_output"]
                    + (case["repetition"] - 3) * 100
                )
            )
            ticks.extend([0, time_ns])
        clock = iter(ticks)
        monkeypatch.setattr(worker.time, "perf_counter_ns", lambda: next(clock))
        sync_calls = []
        with (folder / "raw.jsonl").open("x") as stream:
            worker.measure(FakeLLM(), Obj, lambda: sync_calls.append(True), stream)
        assert len(sync_calls) == 144

    monkeypatch.setattr(subprocess, "run", fake_process)
    run(out, model_paths)
    assert launched == ["Qwen3-4B", "Qwen3-8B", "Qwen3-32B"]
    return out


def test_full_synthetic_calibration_and_reanalysis(synthetic_run):
    report = load(synthetic_run / "report.json")
    assert report == analysis.analyze(synthetic_run)
    assert report["status"] == "review_required"
    for j, model in enumerate(MODELS, 1):
        f = report["fits"][model]
        assert not f["flags"] and f["r2"] > 0.999 and f["n"] == 60
        assert len(f["residuals"]) == 60 and len(f["cells"]) == 12
        assert min(r["index"] for r in f["residuals"]) == 12
        assert f["coefficients"] == pytest.approx(dict(alpha=0.001, beta=j * 1e-6, gamma=(j + 1) * 7e-6))
        for key, (lo, hi) in f["intervals_95"].items():
            assert 0 < lo < f["coefficients"][key] < hi
        assert report["proposed_coefficients"][model] == dict(
            input_coefficient=j * 1000, output_coefficient=7000 * (j + 1)
        )
    folder = synthetic_run / "Qwen3-8B"
    meta = load(folder / "metadata.json")
    meta["gpu"]["uuid"] = "other"
    (folder / "metadata.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="GPU UUID"):
        analysis.analyze(synthetic_run)


def test_flat_input_response_cannot_be_a_reference_rate():
    rows = [
        dict(
            index=c["index"],
            input_tokens=c["requested_input"],
            output_tokens=c["requested_output"],
            elapsed_ns=5_000_000 + 100_000 * c["requested_output"],
        )
        for c in schedule()
        if not c["warmup"]
    ]
    fit = analysis.fit(rows)
    assert fit["r2"] == pytest.approx(1) and "unidentified_beta" in fit["flags"]
    assert protocol.propose(dict.fromkeys(MODELS, fit)) is None


def test_bad_data_or_unreliable_slopes_withhold_rates(synthetic_run):
    folder = synthetic_run / "Qwen3-4B"
    rows = analysis.measurements(folder)
    assert analysis.fit(rows[:1])["flags"] == ["rank_deficient"]
    decreasing = [
        dict(r, elapsed_ns=20_000_000 - r["input_tokens"] * 1000 + 1000 * r["output_tokens"])
        for r in rows
    ]
    fit = analysis.fit(decreasing)
    assert fit["unconstrained"]["beta"] < 0 and fit["coefficients"]["beta"] == 0
    assert "unidentified_beta" in fit["flags"]
    assert protocol.propose(dict.fromkeys(MODELS, fit)) is None
    noisy = [dict(r, elapsed_ns=10**7 + (r["index"] % 2) * 10**8) for r in rows]
    assert "poor_r2" in analysis.fit(noisy)["flags"]
    path = folder / "raw.jsonl"
    raw = path.read_text().splitlines()
    path.write_text("\n".join(raw[:-1]))
    with pytest.raises(ValueError):
        analysis.measurements(folder)
    raw[-1] = json.dumps(dict(json.loads(raw[-1]), output_tokens=999))
    path.write_text("\n".join(raw))
    with pytest.raises(ValueError, match="Invalid"):
        analysis.measurements(folder)


def test_reprice_legacy_raw_usage_and_preserve_every_file(tmp_path, synthetic_run):
    source = tmp_path / "e1"
    source.mkdir()
    protocol_data = dict(
        experiment="E1",
        settings=dict(model="strong", seeds=[101, 202, 303]),
        records=388,
        batch_size=25,
        server=dict(E1_MODEL_SOURCE="/local/Qwen3-8B"),
    )
    rid = digest(protocol_data)
    write_new(source / "protocol.json", dict(protocol=protocol_data, run_id=rid))
    write_new(source / "summary.json", {"existing": "untouched"})
    for rep, seed in enumerate([101, 202, 303], 1):
        folder = source / f"rep-{rep:02d}" / "batches"
        folder.mkdir(parents=True)
        for n in range(16):
            ids = list(range(n * 25, min((n + 1) * 25, 388)))
            base = dict(request=dict(model="strong"), latency_seconds=0.1)
            attempts = []
            if n == 0 and rep == 1:
                attempts = [
                    dict(
                        **base,
                        attempt=1,
                        usage=dict(prompt_tokens=3, completion_tokens=4),
                        outcome="invalid",
                    ),
                    dict(
                        **base,
                        attempt=2,
                        usage=dict(prompt_tokens=6, total_tokens=55),
                        outcome="transient",
                    ),
                    dict(attempt=3, request=base["request"], usage=None, outcome="interrupted"),
                ]
            attempts.append(
                dict(
                    **base,
                    attempt=len(attempts) + 1,
                    outcome="ok",
                    usage=dict(
                        prompt_tokens=10,
                        completion_tokens=1,
                        prompt_tokens_details=dict(cached_tokens=9),
                    ),
                    cost={"normalized_cost": 9999999},
                )
            )
            write_new(
                folder / f"{n:02d}.json",
                dict(
                    identity=dict(run_id=rid, batch=n, ids=ids, seed=seed),
                    attempts=attempts,
                    rows=[dict(idx=i) for i in ids],
                ),
            )
    before = {p: p.read_bytes() for p in source.rglob("*") if p.is_file()}
    report = synthetic_run / "report.json"
    target = tmp_path / "changed.json"
    result = reprice(source, report, target)
    assert result == load(target)
    assert result["aggregate"]["call_count"] == 51
    assert result["aggregate"]["normalized_cost"] == dict(
        total=None, missing_attempts=2, known_sum=(48 * 10 + 3 + 6) * 2000 + (48 + 4) * 21000
    )
    assert result["repetitions"][1]["cost"]["normalized_cost"]["total"] == 16 * 41000
    assert result["aggregate"]["latency_seconds"]["missing_attempts"] == 1
    with pytest.raises(FileExistsError):
        reprice(source, report, target)
    with pytest.raises(ValueError, match="outside"):
        reprice(source, report, source / "summary.json")
    with pytest.raises(ValueError, match="Conflicting"):
        reprice(source, report, target, "Qwen3-4B")
    withheld = tmp_path / "withheld.json"
    write_new(withheld, dict(load(report), status="withheld", proposed_coefficients=None))
    with pytest.raises(ValueError, match="proposal"):
        reprice(source, withheld, target)
    modified = load(report)
    modified["proposed_coefficients"]["Qwen3-8B"]["input_coefficient"] += 1
    write_new(tmp_path / "changed-rates.json", modified)
    with pytest.raises(ValueError, match="proposal"):
        reprice(source, tmp_path / "changed-rates.json", target)
    assert {p: p.read_bytes() for p in source.rglob("*") if p.is_file()} == before
    frozen = reprice(source, None, tmp_path / "frozen.json")
    assert frozen["aggregate"]["normalized_cost"] == dict(
        total=None, missing_attempts=2, known_sum=(48 * 11 + 3 + 4 + 6) * 60
    )
    assert DEFAULT_COEFFICIENTS == {"Qwen3-4B": (36, 26), "Qwen3-8B": (60, 60), "Qwen3-32B": (140, 570)}


def test_slurm_launcher_with_stub(tmp_path):
    bash = shutil.which("bash")
    if os.name == "nt":
        git_bash = Path(os.environ["ProgramFiles"]) / "Git/bin/bash.exe"
        bash = str(git_bash) if git_bash.exists() else None
    if not bash:
        pytest.skip("Requires Bash")
    script = Path(__file__).resolve().parents[1] / "slurm/e0.slurm"
    shutil.copyfile(script, tmp_path / "e0.slurm")
    assert "#SBATCH --gpus-per-node=nvidia_h100_nvl:1" in script.read_text()
    (tmp_path / "e0").mkdir()
    (tmp_path / "e0/__main__.py").touch()
    exe = tmp_path / ".venv/bin/python"
    exe.parent.mkdir(parents=True)
    exe.write_text(
        '#!/usr/bin/env bash\nset -eu\n[[ "$HF_HUB_OFFLINE" == 1 ]]\necho "$@" > call\n', newline="\n"
    )
    exe.chmod(0o755)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("SLURM", "E0_"))}
    args = dict(cwd=tmp_path, env=env, capture_output=True, text=True, timeout=15)
    assert subprocess.run([bash, "e0.slurm"], **args).returncode and not (tmp_path / "call").exists()
    env.update(SLURM_JOB_ID="555", SLURMD_NODENAME="fake", SLURM_SUBMIT_DIR=".", E0_PROJECT_DIR=".")
    subprocess.run([bash, "e0.slurm"], check=True, **args)
    cmd = (tmp_path / "call").read_text()
    assert "-m e0 run --out ./experiments/e0-555" in cmd
    assert "--models ./models/Qwen3-4B ./models/Qwen3-8B ./models/Qwen3-32B" in cmd
