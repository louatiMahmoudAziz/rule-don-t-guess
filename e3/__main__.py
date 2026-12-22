"""Run the four AUDIT E3 queries in one explicitly labeled condition."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import hashlib
from io import StringIO
import os
from pathlib import Path
import platform
from statistics import mean

from e1 import benchmark
from inference_cost import DEFAULT_COEFFICIENTS, PRICING_VERSION
from oolong_pairs import scorer
from .calls import Calls, Config, accounting, preset
from .sandbox import Sandbox
from e0.protocol import utc, write_new

QUERIES = (2, 7, 12, 19)


def inputs(data):
    context = benchmark._context(data)
    benchmark._unlabeled(context)
    questions = {int(it["id"]): it["question"] for it in benchmark._official(data)}
    return context["text"], {qid: questions[qid] for qid in QUERIES}


def probe(cfg):
    with Sandbox(Calls(cfg, StringIO()), "probe") as env:
        result = env.exchange(code="import re\nprint(re.findall('p',context))")
        if result["stdout"].strip() != "['p']" or result["stderr"]:
            raise RuntimeError("REPL failed the persistence probe")
        for code in ("open('/etc/passwd')", "import socket; socket.socket()", "import os; os.fork()"):
            check = env.exchange(code=code)
            if "PermissionError" not in check["stderr"]:
                raise RuntimeError("REPL confinement test failed")


def score(result, target):
    pairs = scorer.parse_pairs(result["answer"])
    precision, recall, f1 = scorer.prf(pairs, target)
    if result["status"] in ("failed", "limit"):
        precision = recall = f1 = 0.0
    return dict(precision=precision, recall=recall, f1=f1, predicted=len(pairs), target=len(target))


def experiment(cfg, data, out):
    from .controller import run_query

    context, questions = inputs(data)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    sources = [*Path(__file__).parent.glob("*.py"), Path(__file__).parents[1] / "inference_cost.py"]
    write_new(
        out / "protocol.json",
        dict(
            experiment="E3",
            created=utc(),
            settings=asdict(cfg),
            depth=1,
            rlms="0.1.3",
            queries=list(QUERIES),
            context_length=benchmark.CONTEXT,
            window=benchmark.WINDOW,
            context_sha256=benchmark.CONTEXT_SHA,
            official_sha256=benchmark.PAIRS_SHA,
            price_version=PRICING_VERSION,
            coefficients=dict(DEFAULT_COEFFICIENTS),
            job=os.getenv("SLURM_JOB_ID"),
            host=platform.node(),
            python=platform.python_version(),
            server={k: os.getenv(k) for k in ("E3_ROOT_PATH", "E3_RECURSIVE_PATH", "E3_VLLM_VERSION")},
            sources={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        ),
    )
    records = []
    rows = []
    for qid, question in questions.items():
        with (out / f"q{qid:02d}.jsonl").open("x", encoding="utf-8") as trace:
            result, attempts = run_query(cfg, context, question, trace)
        rows.append(dict(query_id=qid, **result))
        records.extend(attempts)
        print(f"Query {qid} {result['status']} ({len(attempts)} attempts)", flush=True)
    # Gold is only parsed after every inference trajectory has been sealed.
    targets = benchmark.references(data)[3]
    for row in rows:
        row["pairs"] = score(row, targets[row["query_id"]])
    report = dict(
        variant=cfg.variant,
        queries=rows,
        usage=accounting(records),
        mean_f1=mean(row["pairs"]["f1"] for row in rows),
        failures=sum(row["status"] in ("limit", "failed") for row in rows),
    )
    write_new(out / "summary.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--check", action="store_true", help="Validate data and package offline")
    parser.add_argument("--probe", action="store_true", help="Test the Linux sandbox without inference")
    parser.add_argument("--variant", choices=("pilot", "relaxed", "paper-adapted"), default="relaxed")
    for key, default in asdict(Config()).items():
        if key != "variant":
            parser.add_argument(
                "--" + key.replace("_", "-"), type=type(default), default=argparse.SUPPRESS
            )
    args = vars(parser.parse_args())
    data, out = args.pop("data"), args.pop("out")
    check, do_probe = args.pop("check"), args.pop("probe")
    try:
        cfg = replace(preset(args.pop("variant")), **args)
        if not check and not do_probe:
            if not os.getenv("SLURM_JOB_ID") or not os.getenv("SLURMD_NODENAME"):
                parser.error("Use sbatch slurm/e3.slurm on a Slurm compute node")
            if not out:
                parser.error("--out is required")
        from . import controller

        if check or do_probe:
            inputs(data)
            benchmark.references(data)
            if do_probe:
                probe(cfg)
            print("E3 checks passed with rlms", controller.version("rlms"))
            return
        os.umask(0o077)
        probe(cfg)
        report = experiment(cfg, data, out)
        if report["failures"]:
            parser.exit(2, "Some queries failed or hit limits. Inspect summary.json.\n")
    except (ValueError, KeyError, RuntimeError, OSError, ImportError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
