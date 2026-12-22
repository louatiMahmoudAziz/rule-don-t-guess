"""E0 controller. Each local model runs in a separate, blocking child process."""

from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
import traceback
from pathlib import Path

from .protocol import MODELS, load, require_slurm, settings, utc, write_new


def run(out, paths):
    require_slurm()
    from .analysis import analyze

    out = out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    current = None
    try:
        source = Path(__file__).resolve().parent
        manifest = dict(
            settings=settings(),
            started_utc=utc(),
            job_id=os.environ["SLURM_JOB_ID"],
            node=os.environ["SLURMD_NODENAME"],
            paths={m: str(p.resolve()) for m, p in paths.items()},
            sources={
                p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(source.glob("*.py"))
            },
        )
        write_new(out / "run.json", manifest)
        for path in paths.values():
            if not (path / "config.json").is_file() or not any(path.glob("*.safetensors")):
                raise ValueError(f"Missing local Qwen3 snapshot in {path}")
        uuid = None
        for current in MODELS:
            cmd = [sys.executable, "-m", "e0.worker", "--out", str(out), "--model", current]
            if uuid is not None:
                cmd.extend(["--gpu-uuid", uuid])
            print(f"{utc()} starting {current}", flush=True)
            subprocess.run(cmd, check=True)
            uuid = load(out / current / "metadata.json")["gpu"]["uuid"]
        current = None
        report = analyze(out)
        write_new(out / "report.json", report)
        print(f"E0 proposal {report['status']}. See {out / 'report.json'}")
        return report
    except Exception:
        write_new(
            out / "failure.json", dict(time=utc(), model=current, traceback=traceback.format_exc())
        )
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    live = commands.add_parser("run", help="Slurm compute node only")
    live.add_argument("--out", type=Path, required=True)
    live.add_argument("--models", type=Path, nargs=3, metavar=("4B", "8B", "32B"), required=True)
    offline = commands.add_parser("analyze", help="Recompute fits from an intact E0 run")
    offline.add_argument("--run", type=Path, required=True)
    offline.add_argument("--out", type=Path, required=True)
    price = commands.add_parser("reprice", help="Offline E1 repricing to a separate, new file")
    price.add_argument("--e1", type=Path, required=True)
    pricing = price.add_mutually_exclusive_group(required=True)
    pricing.add_argument("--report", type=Path)
    pricing.add_argument("--frozen-pricing", action="store_true", help="Use the frozen reference table")
    price.add_argument("--model", choices=MODELS, help="Resolve an opaque E1 model alias")
    price.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "run":
            report = run(args.out, dict(zip(MODELS, args.models, strict=True)))
        elif args.command == "analyze":
            from .analysis import analyze

            report = analyze(args.run)
            write_new(args.out, report)
        else:
            from .reprice import reprice

            reprice(args.e1, args.report, args.out, args.model)
            return
        if report["proposed_coefficients"] is None:
            parser.exit(2, "Proposal withheld. Inspect the timing fits and flags.\n")
    except (ValueError, KeyError, RuntimeError, OSError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
