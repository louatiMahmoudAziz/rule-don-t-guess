"""Run the E1 strong-only baseline against a local vLLM chat server."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from dataclasses import asdict
from pathlib import Path
from statistics import mean, stdev

from inference_cost import CostModel, summarize
from scripts import classify
from . import benchmark
from .checkpoints import classify_pass, exclusive, read, save, utc
from .inference import BATCH, TOKENS_PER_RECORD, Settings, endpoint_url


def protocol(settings, rates):
    root = Path(__file__).resolve().parents[1]
    files = [
        *sorted((root / "e1").glob("*.py")),
        root / "inference_cost.py",
        root / "scripts" / "classify.py",
        *(
            root / "oolong_pairs" / name
            for name in ("records.py", "queries.py", "scorer.py", "retry.py", "data.py")
        ),
    ]
    sources = {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    return dict(
        experiment="E1",
        context=benchmark.CONTEXT,
        window=benchmark.WINDOW,
        records=benchmark.COUNT,
        context_sha256=benchmark.CONTEXT_SHA,
        official_pairs_sha256=benchmark.PAIRS_SHA,
        semantics=asdict(benchmark.SEMANTICS),
        batch_size=BATCH,
        max_tokens_per_record=TOKENS_PER_RECORD,
        extra_tokens=200,
        settings=asdict(settings),
        cost_accounting=dict(version=1, cached_input="full_rate", **asdict(rates)),
        prompt=classify.PROMPT,
        schema=classify.SCHEMA,
        sources=sources,
        server={
            key: os.environ.get(key)
            for key in (
                "E1_MODEL_SOURCE",
                "E1_REVISION",
                "E1_VLLM_VERSION",
                "E1_DTYPE",
                "E1_MAX_MODEL_LEN",
                "E1_GENERATION_CONFIG",
            )
        },
    )


def git_version():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def experiment(
    data_dir: Path, out: Path, endpoint: str, settings: Settings, *, rates: CostModel | None = None
):
    endpoint_url(endpoint)
    rates = rates or CostModel.resolve(settings.model)
    inputs = benchmark.questions(data_dir)
    config = protocol(settings, rates)
    run_id = benchmark.digest(config)
    with exclusive(out):
        manifest = out / "protocol.json"
        if manifest.exists():
            if benchmark.digest(read(manifest)["protocol"]) != run_id:
                raise ValueError(
                    "Different protocol, code, inputs, model settings or cost configuration. "
                    "Choose a fresh output directory."
                )
        else:
            if any(p.name not in (".lock", "protocol.json.tmp") for p in out.iterdir()):
                raise ValueError("Output directory contains files without an E1 protocol")
            save(
                manifest,
                dict(run_id=run_id, created_utc=utc(), git_commit=git_version(), protocol=config),
            )

        passes, calls = [], []
        for index, seed in enumerate(settings.seeds, 1):
            directory = out / f"rep-{index:02d}"
            rows, metrics, pass_calls = classify_pass(
                directory, run_id, settings, endpoint, seed, inputs, rates
            )
            passes.append((directory, rows, metrics))
            calls.extend(pass_calls)

        # All predictions are on disk before deriving any reference labels or pair sets.
        reference = benchmark.references(data_dir)
        results = []
        for directory, rows, metrics in passes:
            path = directory / "scores.json"
            if path.exists():
                report = read(path)
                if (
                    report["run_id"] != run_id
                    or report["labels_sha256"] != benchmark.digest(rows)
                    or report["classification"] != metrics
                ):
                    raise ValueError(f"Results conflict with classification checkpoints in {directory}")
            else:
                report = dict(
                    run_id=run_id,
                    labels_sha256=benchmark.digest(rows),
                    classification=metrics,
                    **benchmark.score(rows, reference),
                )
                save(path, report)
            results.append({k: v for k, v in report.items() if k != "queries"})

        values = {"classification_accuracy": [r["classification_accuracy"] for r in results]}
        for metric in ("precision", "recall", "f1"):
            values["macro_" + metric] = [r["macro"][metric] for r in results]
        aggregate = {key: dict(mean=mean(v), sample_sd=stdev(v)) for key, v in values.items()}
        aggregate["cost"] = summarize(calls)
        summary = dict(run_id=run_id, repetitions=results, aggregate=aggregate)
        save(out / "summary.json", summary)
        return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument(
        "--check", action="store_true", help="Verify data and all official answers without inference"
    )
    parser.add_argument("--out", type=Path, default=Path("results/e1"))
    parser.add_argument("--endpoint", default="http://127.0.0.1:8000/v1/chat/completions")
    parser.add_argument("--model", help="Exact strong model id served by vLLM")
    parser.add_argument("--cost-model", help="Model to use for cost accounting when --model is an alias")
    parser.add_argument(
        "--cost-coefficients",
        nargs=2,
        type=int,
        metavar=("INPUT", "OUTPUT"),
        help="Override the model's two nonnegative integer token coefficients",
    )
    parser.add_argument("--seeds", type=int, nargs=3, default=Settings.seeds)
    parser.add_argument("--temperature", type=float, default=Settings.temperature)
    parser.add_argument("--top-p", type=float, default=Settings.top_p)
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--timeout", type=float, default=Settings.timeout)
    parser.add_argument(
        "--retries", type=int, default=Settings.retries, help="Additional schema attempts"
    )
    parser.add_argument(
        "--api-retries", type=int, default=Settings.api_retries, help="Extra transient attempts"
    )
    args = parser.parse_args()
    try:
        rates = None
        if args.model:
            rates = CostModel.resolve(
                args.model,
                cost_model=args.cost_model,
                coefficients=tuple(args.cost_coefficients) if args.cost_coefficients else None,
            )
        elif args.cost_model or args.cost_coefficients:
            parser.error("Cost options require --model")
        if args.check:
            benchmark.references(args.data)
            print("E1 validated window 12, 388 records and all 20 official answers. No model calls.")
            return
        if not args.model:
            parser.error("--model is required for live classification")
        settings = Settings(
            model=args.model,
            seeds=tuple(args.seeds),
            temperature=args.temperature,
            top_p=args.top_p,
            disable_thinking=args.disable_thinking,
            timeout=args.timeout,
            retries=args.retries,
            api_retries=args.api_retries,
        )
        result = experiment(args.data, args.out, args.endpoint, settings, rates=rates)
        print(json.dumps(result["aggregate"], indent=2))
        print("Summary written to", args.out / "summary.json")
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
