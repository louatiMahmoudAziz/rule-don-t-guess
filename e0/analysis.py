"""Offline nonnegative timing fits and conservative, proposal-only scaling."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .protocol import ENGINE, MODELS, SEED, VERSION, digest, load, prompt, propose, schedule, settings

NAMES = ("alpha", "beta", "gamma")
BOOTSTRAPS = 2000
MIN_R2 = 0.98
MAX_CELL_BIAS = 0.20
MAX_RELATIVE_WIDTH = 1.0
MIN_SPAN_SECONDS = 1e-9


def _nnls(x, targets):
    """Solve all columns together. With three variables there are only eight faces to check."""
    scales = np.linalg.norm(x, axis=0)
    design = x / scales
    best = np.zeros((3, targets.shape[1]))
    errors = np.sum(targets**2, axis=0)  # origin
    for mask in range(1, 8):
        active = [j for j in range(3) if mask & (1 << j)]
        candidate = np.zeros_like(best)
        candidate[active] = np.linalg.pinv(design[:, active]) @ targets
        rss = np.sum((targets - design @ candidate) ** 2, axis=0)
        take = (candidate >= 0).all(axis=0) & (rss < errors)
        best[:, take] = candidate[:, take]
        errors[take] = rss[take]
    return best / scales[:, None]


def fit(rows, seed=SEED):
    """Fit seconds per call using measured rows only. Resample repetitions within each shape."""
    x = np.array([[1, r["input_tokens"], r["output_tokens"]] for r in rows], dtype=float)
    y = np.array([r["elapsed_ns"] for r in rows], dtype=float) / 1e9
    if len(rows) < 3 or np.linalg.matrix_rank(x) < 3:
        return dict(flags=["rank_deficient"], coefficients=None, n=len(rows))
    if not np.isfinite(y).all() or np.any(y <= 0):
        raise ValueError("Measurement times must be finite and positive")

    rng = np.random.default_rng(seed)
    targets = np.empty((len(rows), BOOTSTRAPS + 1))
    targets[:, 0] = y
    cells = {}
    for i, row in enumerate(rows):
        cells.setdefault((row["input_tokens"], row["output_tokens"]), []).append(i)
    for indices in cells.values():
        targets[indices, 1:] = rng.choice(y[indices], size=(len(indices), BOOTSTRAPS))
    fits = _nnls(x, targets)
    estimate = fits[:, 0]
    intervals = np.quantile(fits[:, 1:], [0.025, 0.975], axis=1).T
    predicted = x @ estimate
    residuals = y - predicted
    spread = float(np.sum((y - y.mean()) ** 2))
    r2 = 1 - float(residuals @ residuals) / spread if spread > 0 else None
    cell_errors = [
        dict(
            input_tokens=i,
            output_tokens=o,
            mean_seconds=float(y[group].mean()),
            relative_bias=float(residuals[group].mean() / y[group].mean()),
        )
        for (i, o), group in sorted(cells.items())
    ]
    flags = []
    if r2 is None or r2 < MIN_R2:
        flags.append("poor_r2")
    if max(abs(c["relative_bias"]) for c in cell_errors) > MAX_CELL_BIAS:
        flags.append("poor_cell_fit")
    if any(len(g) < 2 for g in cells.values()):
        flags.append("insufficient_repeats")
    for j in (1, 2):
        lo, hi = intervals[j]
        # Roundoff in a perfectly flat series can produce a tiny positive slope.
        if lo * np.ptp(x[:, j]) <= MIN_SPAN_SECONDS or hi - lo > MAX_RELATIVE_WIDTH * estimate[j]:
            flags.append(f"unidentified_{NAMES[j]}")
    return dict(
        n=len(rows),
        flags=flags,
        r2=r2,
        rmse_seconds=float(np.sqrt(np.mean(residuals**2))),
        mae_seconds=float(np.abs(residuals).mean()),
        coefficients=dict(zip(NAMES, estimate.tolist())),
        unconstrained=dict(zip(NAMES, np.linalg.lstsq(x, y, rcond=None)[0].tolist())),
        intervals_95=dict(zip(NAMES, intervals.tolist())),
        bootstrap_seed=seed,
        intercept_at_boundary=bool(estimate[0] == 0),
        warnings=["intercept_unresolved"] if intervals[0, 0] <= MIN_SPAN_SECONDS else [],
        cells=cell_errors,
        residuals=[
            dict(index=row["index"], predicted_seconds=float(p), residual_seconds=float(e))
            for row, p, e in zip(rows, predicted, residuals, strict=True)
        ],
    )


def measurements(folder: Path):
    raw = [json.loads(line) for line in (folder / "raw.jsonl").read_bytes().splitlines()]
    rows = []
    for case, row in zip(schedule(), raw, strict=True):
        expected = digest(prompt(case))
        if (
            any(row[k] != v for k, v in case.items())
            or row["status"] != "ok"
            or row["finish_reason"] != "length"
            or row["cached_tokens"] not in (None, 0)
            or row["input_tokens"] != case["requested_input"]
            or row["output_tokens"] != case["requested_output"]
            or row["input_sha256"] != expected
            or row["actual_input_sha256"] != expected
            or type(row["elapsed_ns"]) is not int
            or row["elapsed_ns"] <= 0
        ):
            raise ValueError(f"Invalid {folder.name} measurement at index {case['index']}")
        if not case["warmup"]:
            rows.append(row)
    return rows


def analyze(out: Path):
    manifest = load(out / "run.json")
    if manifest["settings"] != settings() or (out / "failure.json").exists():
        raise ValueError("Incomplete or incompatible E0 run")
    fits = {}
    provenance = {}
    environment = None
    for index, model in enumerate(MODELS):
        folder = out / model
        meta = load(folder / "metadata.json")
        effective = load(folder / "effective.json")
        gpu = meta["gpu"]
        if (
            (folder / "failure.json").exists()
            or meta["model"] != model
            or meta["job_id"] != manifest["job_id"]
            or meta["software"]["vllm"] != VERSION
            or gpu["name"] != settings()["gpu"]
            or not gpu["uuid"]
            or any(
                effective[key] != ENGINE[key]
                for key in (
                    "dtype",
                    "max_model_len",
                    "max_num_seqs",
                    "tensor_parallel_size",
                    "enable_prefix_caching",
                )
            )
        ):
            raise ValueError(f"Incompatible worker metadata for {model}")
        current = (gpu["uuid"], meta["hostname"], meta["software"])
        if environment is not None and current != environment:
            raise ValueError("GPU UUID, host or software changed between models")
        environment = current
        rows = measurements(folder)
        provenance[model] = dict(
            content_sha256=meta["checkpoint"]["content_sha256"], measurements_sha256=digest(rows)
        )
        fits[model] = fit(rows, SEED + index)
    proposal = propose(fits)
    return dict(
        experiment="E0",
        job_id=manifest["job_id"],
        provenance=provenance,
        gpu_uuid=environment[0],
        fits=fits,
        proposed_coefficients=proposal,
        status="review_required" if proposal else "withheld",
        analysis=dict(
            seconds=True,
            numpy=np.__version__,
            bootstraps=BOOTSTRAPS,
            min_r2=MIN_R2,
            max_cell_bias=MAX_CELL_BIAS,
            max_relative_width=MAX_RELATIVE_WIDTH,
            min_span_seconds=MIN_SPAN_SECONDS,
        ),
    )
