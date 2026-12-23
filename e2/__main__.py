"""E2 paired comparison. Supply a complete E5 cheap-cache directory."""

import argparse
import os
from pathlib import Path
from e3.calls import Config
from .runner import Design, experiment


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", required=True, type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--check", "--probe", action="store_true")
    p.add_argument("--variant", choices=["paired"], default="paired")
    p.add_argument("--seeds", type=int, nargs=2, default=Design.seeds)
    p.add_argument("--cap", type=int, default=Design.cap)
    for key in (
        "root",
        "recursive",
        "root_port",
        "recursive_port",
        "context_limit",
        "max_calls",
        "max_cost",
        "max_tokens",
        "retries",
        "request_seconds",
    ):
        default = getattr(Config, key)
        p.add_argument("--" + key.replace("_", "-"), type=type(default), default=default)
    args = vars(p.parse_args())
    check, cache, data, out = (args.pop(k) for k in ("check", "cache", "data", "out"))
    args.pop("variant")
    if not check and (not out or not os.getenv("SLURM_JOB_ID") or not os.getenv("SLURMD_NODENAME")):
        p.error("Use sbatch slurm/e2.slurm with a fresh destination")
    os.umask(0o077)
    try:
        design = Design(tuple(args.pop("seeds")), args.pop("cap"))
        cfg = Config(**args, seed=design.seeds[0])
        result = experiment(cfg, data, out, cache, design, check=check)
        if check:
            print("E2 data and initial cache validated")
        elif result["failures"]:
            p.exit(2, "Incomplete trajectories scored zero. See summary.json.\n")
    except (ValueError, KeyError, RuntimeError, OSError, ImportError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
