"""One Slurm-only vLLM process. The parent never initializes CUDA."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import subprocess
import sys
import time
import traceback
from pathlib import Path

from .protocol import (
    ENGINE,
    MODELS,
    SAMPLING,
    VERSION,
    digest,
    load,
    prompt,
    require_slurm,
    schedule,
    settings,
    utc,
    write_new,
)


def checkpoint(path, model):
    """Identify the actual local weights even when a Hub revision wasn't retained."""
    path = path.resolve(strict=True)
    config = load(path / "config.json")
    if (
        config.get("model_type") != "qwen3"
        or (config.get("hidden_size"), config.get("num_hidden_layers")) != MODELS[model]
        or config.get("vocab_size", 0) < 120000
        or config.get("quantization_config") is not None
    ):
        raise ValueError(f"Expected dense {model} in {path}")
    weights = sorted(path.glob("*.safetensors"))
    if not weights:
        raise ValueError(f"No local safetensors in {path}")
    revisions = set()
    if path.parent.name == "snapshots" and re.fullmatch("[0-9a-f]{40}", path.name):
        revisions.add(path.name)
    hashes = {}
    for file in [path / "config.json", *weights]:
        metadata = path / ".cache/huggingface/download" / (file.name + ".metadata")
        if metadata.is_file():
            revision = metadata.read_text().splitlines()[0]
            if re.fullmatch("[0-9a-f]{40}", revision):
                revisions.add(revision)
        with file.open("rb") as stream:
            hashes[file.name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return dict(
        path=str(path),
        content_sha256=digest(hashes),
        files=hashes,
        hub_revisions=sorted(revisions),
    )


def device(torch, expected_uuid):
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Exactly one GPU must be visible")
    props = torch.cuda.get_device_properties(0)
    uuid = str(props.uuid)
    if props.name != settings()["gpu"] or uuid in ("", "None") or not torch.cuda.is_bf16_supported():
        raise RuntimeError(f"Expected a BF16-capable H100 NVL, got {props.name} ({uuid})")
    if expected_uuid is not None and uuid != expected_uuid:
        raise RuntimeError(f"GPU changed from {expected_uuid} to {uuid}")
    return dict(name=props.name, uuid=uuid, visible_devices=os.getenv("CUDA_VISIBLE_DEVICES"))


def software(torch):
    driver = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True, timeout=15
    ).splitlines()[0]
    return dict(
        python=sys.version,
        platform=platform.platform(),
        cuda=torch.version.cuda,
        driver=driver,
        **{
            name: importlib.metadata.version(name) for name in ("torch", "vllm", "transformers", "numpy")
        },
    )


def validate_engine(llm):
    cfg = llm.llm_engine.vllm_config
    effective = dict(
        dtype=str(cfg.model_config.dtype).removeprefix("torch."),
        max_model_len=cfg.model_config.max_model_len,
        max_num_seqs=cfg.scheduler_config.max_num_seqs,
        tensor_parallel_size=cfg.parallel_config.tensor_parallel_size,
        enable_prefix_caching=cfg.cache_config.enable_prefix_caching,
    )
    if any(value != ENGINE[key] for key, value in effective.items()) or cfg.model_config.quantization:
        raise RuntimeError(f"Incompatible effective engine configuration: {effective}")
    return effective


def measure(llm, sampling_params, synchronize, stream):
    for case in schedule():
        ids = prompt(case)
        length = case["requested_output"]
        row = dict(
            **case,
            started_utc=utc(),
            input_sha256=digest(ids),
            status="failed",
            input_tokens=None,
            output_tokens=None,
            elapsed_ns=None,
        )
        try:
            params = sampling_params(min_tokens=length, max_tokens=length, **SAMPLING)
            prompts = [{"prompt_token_ids": ids.copy()}]
            synchronize()
            start = time.perf_counter_ns()
            try:
                results = llm.generate(prompts, params, use_tqdm=False)
                synchronize()
            finally:
                row["elapsed_ns"] = time.perf_counter_ns() - start
            (result,) = results
            (output,) = result.outputs
            actual = result.prompt_token_ids
            row.update(
                input_tokens=len(actual) if actual is not None else None,
                output_tokens=len(output.token_ids),
                finish_reason=output.finish_reason,
                cached_tokens=result.num_cached_tokens,
                actual_input_sha256=digest(actual),
            )
            if actual != ids or len(output.token_ids) != length:
                raise ValueError("Returned input IDs or output length differ from request")
            if (
                result.num_cached_tokens not in (None, 0)
                or not result.finished
                or output.finish_reason != "length"
            ):
                raise ValueError("Unexpected cache hit or termination")
            if row["elapsed_ns"] <= 0:
                raise ValueError("Invalid duration")
            row["status"] = "ok"
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()


def run(out: Path, model: str, expected_uuid: str | None):
    require_slurm()
    manifest = load(out / "run.json")
    if manifest["settings"] != settings() or manifest["job_id"] != os.environ["SLURM_JOB_ID"]:
        raise ValueError("Worker protocol or Slurm job mismatch")
    if importlib.metadata.version("vllm") != VERSION:
        raise RuntimeError(f"Requires vLLM {VERSION}")
    # Keep the engine in this process so CUDA synchronization and process exit cover its GPU work.
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        VLLM_NO_USAGE_STATS="1",
        VLLM_ENABLE_V1_MULTIPROCESSING="0",
    )
    import torch
    from vllm import LLM, SamplingParams

    gpu = device(torch, expected_uuid)
    source = checkpoint(Path(manifest["paths"][model]), model)
    folder = out / model
    write_new(
        folder / "metadata.json",
        dict(
            model=model,
            checkpoint=source,
            gpu=gpu,
            software=software(torch),
            hostname=platform.node(),
            job_id=manifest["job_id"],
            pid=os.getpid(),
            started_utc=utc(),
        ),
    )
    llm = LLM(model=source["path"], **ENGINE)
    write_new(folder / "effective.json", validate_engine(llm))
    with (folder / "raw.jsonl").open("x", encoding="utf-8") as stream:
        measure(llm, SamplingParams, torch.cuda.synchronize, stream)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--gpu-uuid")
    args = parser.parse_args()
    require_slurm()
    folder = args.out / args.model
    folder.mkdir()
    try:
        run(args.out, args.model, args.gpu_uuid)
    except Exception:
        write_new(folder / "failure.json", dict(time=utc(), traceback=traceback.format_exc()))
        raise


if __name__ == "__main__":
    main()
