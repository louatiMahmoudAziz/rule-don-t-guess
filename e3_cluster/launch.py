"""One supervisor per Slurm node. The first node owns the unmodified E3 CLI."""

from __future__ import annotations

import asyncio
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import secrets
import socket

from e0.protocol import utc, write_new
from . import link, runtime
from .runtime import MODELS, ROLES


def free_port():
    with socket.socket() as sock:
        sock.bind((link.LOCAL, 0))
        return sock.getsockname()[1]


def publish(logs, role, **fields):
    # Use atomic publication on the private shared filesystem. No keys or tokens here.
    path = logs / f"{role}.json"
    temp = path.with_suffix(".tmp")
    write_new(temp, fields)
    temp.rename(path)


async def peer(logs, role):
    path = logs / f"{role}.json"
    while not path.is_file():
        await asyncio.sleep(0.25)
    return json.loads(path.read_bytes())


async def receive(reader, expected, timeout):
    async with asyncio.timeout(timeout):
        if await reader.readline() != expected:
            raise ConnectionError("Missing response from E3 peer")


def describe(rank, node, device, port):
    return dict(
        role=ROLES[rank],
        rank=rank,
        node=node,
        cuda_visible_devices=device,
        model=MODELS[rank],
        vllm_host=link.LOCAL,
        vllm_port=port,
        vllm_version=os.environ["E3_VLLM_VERSION"],
    )


async def recursive(logs, info, ctx, cert, address, context):
    control = asyncio.get_running_loop().create_future()
    async with asyncio.timeout(120):
        root = await peer(logs, "root")
        ctx.load_verify_locations(cadata=root["certificate"])
    server = await asyncio.start_server(
        partial(link.relay_remote, control=control, port=info["vllm_port"]),
        address,
        0,
        ssl=ctx,
        ssl_handshake_timeout=8,
    )
    async with server:
        port = server.sockets[0].getsockname()[1]
        publish(logs, "recursive", certificate=cert, info=info, address=address, port=port)
        async with asyncio.timeout(120):
            reader, writer = await control
        try:
            async with asyncio.timeout(180):
                key = await link.handshake((reader, writer))
                command = await reader.readline()
            if command == b"done\n":
                return 0
            if command != b"start\n":
                raise ConnectionError("Controller stopped before startup")

            async def until_done():
                writer.write(b"healthy\n")
                await writer.drain()
                await receive(reader, b"done\n", 4 * 3600)
                return 0

            return await runtime.serve(1, info["vllm_port"], context, key, logs, until_done)
        finally:
            await link.close(writer)


def deployment(variant, root, remote, proxy, preflight):
    return dict(
        experiment="E3",
        topology="two-node",
        created=utc(),
        preflight_only=preflight,
        job=os.environ["SLURM_JOB_ID"],
        partition=os.environ["SLURM_JOB_PARTITION"],
        condition=variant,
        gpus_per_node=1,
        gpu_type="nvidia_h100_nvl",
        controller=root["node"],
        root=root,
        recursive=remote["info"],
        transport=dict(
            protocol="TLSv1.3",
            authentication="mutual TLS and per-job bearer",
            local_proxy_host=link.LOCAL,
            local_proxy_port=proxy,
            recursive_address=remote["address"],
            tls_port=remote["port"],
        ),
        launcher_sources={
            f.name: hashlib.sha256(f.read_bytes()).hexdigest()
            for f in Path(__file__).parent.glob("*.py")
        },
    )


async def attach_metadata(out, meta, child):
    """Link the sidecar to E3's exact immutable protocol as soon as it is complete."""
    path = out / "protocol.json"
    while True:
        try:
            raw = path.read_bytes()
            p = json.loads(raw)
            break
        except (FileNotFoundError, json.JSONDecodeError):
            if child.returncode is not None:
                raise RuntimeError("E3 exited without a complete protocol")
            await asyncio.sleep(0.2)
    if (
        p["experiment"] != "E3"
        or p["job"] != meta["job"]
        or p["settings"]["variant"] != meta["condition"]
        or p["settings"]["root_port"] != meta["root"]["vllm_port"]
        or p["settings"]["recursive_port"] != meta["transport"]["local_proxy_port"]
    ):
        raise ValueError("Deployment disagrees with E3 protocol")
    write_new(out / "deployment.json", dict(**meta, protocol_sha256=hashlib.sha256(raw).hexdigest()))


async def conduct(logs, meta, args, ports, context, key, channel):
    reader, writer = channel
    command = runtime.runner_command(meta["condition"], args, ports, context)
    async with asyncio.timeout(150):
        async with runtime.process([*command, "--probe"]) as probe:
            if await probe.wait() != 0:
                raise RuntimeError("E3 data or REPL probe failed")
    write_new(logs / "deployment.json", meta)
    print("Bidirectional TLS and E3 preflight passed", flush=True)
    if meta["preflight_only"]:
        return 0

    writer.write(b"start\n")
    await writer.drain()

    async def run():
        await receive(reader, b"healthy\n", int(os.getenv("E3_STARTUP_SECONDS", "1200")) + 10)
        async with asyncio.timeout(30):
            await runtime.readiness(ports[1], MODELS[1], key, check_auth=True)
        async with runtime.process(command, E3_API_KEY=key) as child:
            await attach_metadata(Path(os.environ["E3_OUT"]), meta, child)
            result = await runtime.supervise(child.wait(), reader.read(1), runtime.watchdog(ports, key))
            return result if result >= 0 else 128 - result

    return await runtime.serve(0, ports[0], context, key, logs, run)


async def leader(logs, info, ctx, cert, context, variant, args, preflight):
    publish(logs, "root", certificate=cert, info=info)
    async with asyncio.timeout(120):
        remote = await peer(logs, "recursive")
        if remote["info"]["node"] != os.environ["E3_SECOND_NODE"]:
            raise RuntimeError("Unexpected recursive node")
        ctx.load_verify_locations(cadata=remote["certificate"])
        address = (remote["address"], remote["port"])
        channel = await link.dial(ctx, address)
    writer = channel[1]
    try:
        async with asyncio.timeout(10):
            key = await link.handshake(channel, key=secrets.token_hex(32))
        local = await asyncio.start_server(
            partial(link.relay_local, ctx=ctx, address=address, key=key), link.LOCAL, 0
        )
        async with local:
            proxy = local.sockets[0].getsockname()[1]
            port = info["vllm_port"]
            if port == proxy:
                raise RuntimeError("Root port conflict")
            meta = deployment(variant, info, remote, proxy, preflight)
            result = await conduct(logs, meta, args, (port, proxy), context, key, channel)
            writer.write(b"done\n")
            await writer.drain()
            return result
    finally:
        await link.close(writer)
