"""Entrypoint for slurm/e3-two-node.slurm. Run once on each allocated GPU node."""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import fields
import ipaddress
import os
from pathlib import Path
import signal
import socket
import subprocess

from e3.calls import Config
from . import launch, link, runtime


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("condition", choices=("pilot", "relaxed", "paper-adapted"))
    parser.add_argument(
        "--preflight", action="store_true", help="Check TLS, data and isolation without serving"
    )
    # E3 alone supplies experimental defaults. Reserve model and endpoint controls for Slurm.
    for field in fields(Config):
        if isinstance(field.default, int) and field.name not in (
            "root_port",
            "recursive_port",
            "context_limit",
        ):
            parser.add_argument("--" + field.name.replace("_", "-"), type=int)
    args = vars(parser.parse_args(argv))
    variant, preflight = args.pop("condition"), args.pop("preflight")
    extra = [
        item for k, v in args.items() if v is not None for item in ("--" + k.replace("_", "-"), str(v))
    ]
    return variant, preflight, extra


def allocation(env):
    hosts = (env["E3_FIRST_NODE"], env["E3_SECOND_NODE"])
    rank = int(env["SLURM_PROCID"])
    device = env["CUDA_VISIBLE_DEVICES"]
    if (
        not env["SLURM_JOB_ID"]
        or env["SLURM_JOB_PARTITION"] != "short-gpu"
        or env["SLURM_JOB_NUM_NODES"] != "2"
        or env["SLURM_NTASKS"] != "2"
        or rank not in (0, 1)
        or env["SLURM_NODEID"] != str(rank)
        or env["SLURM_LOCALID"] != "0"
        or not all(hosts)
        or hosts[0] == hosts[1]
        or hosts[rank] != env["SLURMD_NODENAME"]
        or not device.strip()
        or "," in device
        or device in ("-1", "NoDevFiles")
    ):
        raise ValueError("Expected two distinct allocated hosts with one GPU and one task per host")
    return rank, hosts[rank], device


def check_files(rank, logs):
    mode = logs.stat()
    if logs.is_symlink() or mode.st_uid != os.getuid() or mode.st_mode & 0o077:
        raise PermissionError("Expected a private job-owned rendezvous directory")
    model = Path(os.environ["E3_" + runtime.ROLES[rank].upper() + "_PATH"])
    venv = Path(os.environ["E3_VENV"]) / "bin"
    if (
        not (model / "config.json").is_file()
        or not os.access(venv / "vllm", os.X_OK)
        or Path(os.environ["E3_OUT"]).exists()
    ):
        raise ValueError("Check the local model, vLLM executable and fresh E3 destination")
    version = subprocess.check_output(
        [str(venv / "python"), "-c", 'from importlib.metadata import version; print(version("vllm"))'],
        text=True,
        timeout=30,
    ).strip()
    if version != "0.24.0":
        raise ValueError("Expected vLLM 0.24.0")
    os.environ["E3_VLLM_VERSION"] = version


async def main():
    variant, preflight, args = options()
    rank, node, device = allocation(os.environ)
    logs = Path(os.environ["E3_PAIR_LOGS"])
    check_files(rank, logs)
    task = asyncio.current_task()
    loop = asyncio.get_running_loop()

    def cancel():
        if not task.cancelling():
            task.cancel()

    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, cancel)
    ctx, cert = link.identity(bool(rank))
    info = launch.describe(rank, node, device, launch.free_port())
    context = int(os.getenv("E3_CONTEXT_LIMIT", "32768"))
    if rank == 0:
        return await launch.leader(logs, info, ctx, cert, context, variant, args, preflight)
    address = socket.gethostbyname(node)
    ip = ipaddress.ip_address(address)
    if ip.is_loopback or ip.is_unspecified or ip.is_multicast:
        raise ValueError("Expected a routable address for the allocated recursive node")
    return await launch.recursive(logs, info, ctx, cert, address, context)


if __name__ == "__main__":
    os.umask(0o077)
    try:
        raise SystemExit(asyncio.run(main()))
    except asyncio.CancelledError:
        raise SystemExit(143) from None
