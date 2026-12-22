"""Shared E0 design. No dataset, tokenizer or accelerator imports."""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
from datetime import datetime, timezone
from itertools import product
from pathlib import Path

# Expected (hidden width, layer count) for the three dense Qwen3 checkpoints.
MODELS = {"Qwen3-4B": (2560, 36), "Qwen3-8B": (4096, 36), "Qwen3-32B": (5120, 64)}
INPUTS = (256, 1024, 4096)
OUTPUTS = (1, 64, 256, 512)
REPETITIONS = 5
SEED = 1729
VERSION = "0.24.0"
ENGINE = dict(
    dtype="bfloat16",
    max_model_len=8192,
    max_num_seqs=1,
    tensor_parallel_size=1,
    enable_prefix_caching=False,
    skip_tokenizer_init=True,
    generation_config="vllm",
    load_format="safetensors",
    seed=SEED,
)
SAMPLING = dict(n=1, temperature=0.0, ignore_eos=True, detokenize=False)


def utc():
    return datetime.now(timezone.utc).isoformat()


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def load(path: Path):
    return json.loads(path.read_bytes())


def write_new(path: Path, data):
    encoded = json.dumps(data, indent=2, allow_nan=False) + "\n"
    with path.open("x", encoding="utf-8") as file:
        file.write(encoded)


def require_slurm():
    if not os.getenv("SLURM_JOB_ID") or not os.getenv("SLURMD_NODENAME"):
        raise RuntimeError("E0 measurements require a Slurm compute node. Submit slurm/e0.slurm")


def schedule():
    """A separate warm-up sweep precedes a shuffle of the entire measured factorial."""
    warmups = [(i, o, 0) for i, o in product(INPUTS, OUTPUTS)]
    trials = list(product(INPUTS, OUTPUTS, range(1, REPETITIONS + 1)))
    random.Random(SEED).shuffle(trials)
    for index, (inputs, outputs, rep) in enumerate(warmups + trials):
        yield dict(
            index=index,
            warmup=rep == 0,
            repetition=rep,
            requested_input=inputs,
            requested_output=outputs,
        )


def prompt(case):
    # Match inputs across all models and output lengths, including distinct warm-up inputs.
    length = case["requested_input"]
    rng = random.Random(f"E0:{SEED}:{length}:{case['repetition']}")
    return [rng.randrange(1000, 120000) for _ in range(length)]


def settings():
    return dict(
        experiment="E0",
        version=1,
        models=list(MODELS),
        vllm=VERSION,
        engine=ENGINE,
        sampling=SAMPLING,
        seed=SEED,
        input_lengths=list(INPUTS),
        output_lengths=list(OUTPUTS),
        repetitions=REPETITIONS,
        warmups_per_shape=1,
        concurrency=1,
        vllm_v1_multiprocessing=False,
        gpu="NVIDIA H100 NVL",
        token_id_range=[1000, 119999],
        min_tokens="requested_output",
        max_tokens="requested_output",
        schedule_sha256=digest(list(schedule())),
    )


def propose(fits):
    """Use one denominator for all six rates. Never promote a flagged or degenerate fit."""
    if set(fits) != set(MODELS) or any(f["flags"] for f in fits.values()):
        return None
    reference = fits["Qwen3-4B"]["coefficients"]["beta"]
    if not math.isfinite(reference) or reference <= 0:
        return None
    result = {}
    for model, fit_result in fits.items():
        c = fit_result["coefficients"]
        scaled = [1000 * c[slope] / reference for slope in ("beta", "gamma")]
        if any(not math.isfinite(s) or round(s) < 1 for s in scaled):
            return None
        result[model] = dict(input_coefficient=round(scaled[0]), output_coefficient=round(scaled[1]))
    return result
