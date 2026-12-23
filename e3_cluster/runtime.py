"""Supervise local children and exercise service health without invoking inference."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager, suppress
import http.client
import json
import os
from pathlib import Path
import signal
import sys

from .link import LOCAL

MODELS = ("Qwen3-32B", "Qwen3-4B")
ROLES = ("root", "recursive")


def server_command(rank, port, context):
    model = MODELS[rank]
    path = os.environ["E3_" + ROLES[rank].upper() + "_PATH"]
    return [
        str(Path(os.environ["E3_VENV"]) / "bin/vllm"),
        "serve",
        path,
        "--served-model-name",
        model,
        "--host",
        LOCAL,
        "--port",
        str(port),
        "--dtype",
        "bfloat16",
        "--max-model-len",
        str(context),
        "--generation-config",
        "vllm",
        "--max-num-seqs",
        "1",
    ]


def runner_command(variant, args, ports, context, probe=False):
    cmd = [
        sys.executable,
        "-u",
        "-m",
        "e3",
        *args,
        "--variant",
        variant,
        "--data",
        os.environ["E3_DATA_DIR"],
        "--out",
        os.environ["E3_OUT"],
        "--root",
        MODELS[0],
        "--recursive",
        MODELS[1],
        "--root-port",
        str(ports[0]),
        "--recursive-port",
        str(ports[1]),
        "--context-limit",
        str(context),
    ]
    if probe:
        cmd.append("--probe")
    return cmd


async def stop(child):
    """Terminate the process group even if the vLLM frontend has already exited."""
    if os.name != "posix":
        if child.returncode is None:
            child.terminate()
        await child.wait()
        return
    with suppress(ProcessLookupError):
        os.killpg(child.pid, signal.SIGTERM)
        for _ in range(50):
            await asyncio.sleep(0.2)
            os.killpg(child.pid, 0)
        os.killpg(child.pid, signal.SIGKILL)
    await child.wait()


@asynccontextmanager
async def process(command, *, stdout=None, **secrets):
    env = {
        k: v for k, v in os.environ.items() if k not in ("VLLM_API_KEY", "E3_API_KEY", "SSLKEYLOGFILE")
    }
    child = await asyncio.create_subprocess_exec(
        *command,
        env={**env, **secrets},
        start_new_session=True,
        stdout=stdout,
        stderr=asyncio.subprocess.STDOUT if stdout else None,
    )
    try:
        yield child
    finally:
        await stop(child)


async def supervise(work, *guards):
    """Any early server exit or control disconnect invalidates the running step."""
    tasks = [asyncio.create_task(coro) for coro in (work, *guards)]
    try:
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for guard in tasks[1:]:
            if guard in done:
                guard.result()
                raise RuntimeError("Server or peer exited before completion")
        return tasks[0].result()
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


def get(port, path, key):
    connection = http.client.HTTPConnection(LOCAL, port, timeout=5)
    try:
        connection.request("GET", path, headers={"Authorization": "Bearer " + key})
        response = connection.getresponse()
        return response.status, response.read()
    finally:
        connection.close()


def healthy(port, model, key, *, check_auth=False):
    try:
        if check_auth:
            status, _ = get(port, "/v1/models", "invalid-preflight-key")
            if status >= 500:
                return False
            if status not in (401, 403):
                raise RuntimeError(f"{model} failed bearer authentication check")
        if get(port, "/health", key)[0] != 200:
            return False
        status, raw = get(port, "/v1/models", key)
        if status >= 500:
            return False
        if status != 200 or model not in [item["id"] for item in json.loads(raw)["data"]]:
            raise RuntimeError(f"Unauthorized or unexpected model for {model}")
        return True
    except (OSError, http.client.HTTPException):
        return False


async def readiness(port, model, key, *, check_auth):
    while not await asyncio.to_thread(healthy, port, model, key, check_auth=check_auth):
        await asyncio.sleep(2)


async def watchdog(ports, key):
    failures = 0
    while True:
        await asyncio.sleep(30)
        checks = await asyncio.gather(
            *(asyncio.to_thread(healthy, p, m, key) for p, m in zip(ports, MODELS, strict=True))
        )
        failures = 0 if all(checks) else failures + 1
        if failures >= 3:
            raise RuntimeError("Three successive vLLM health checks failed")


async def serve(rank, port, context, key, logs, work):
    """Model startup and service lifetime belong to a single Slurm rank."""
    model = MODELS[rank]
    with (logs / (ROLES[rank] + ".log")).open("xb") as log:
        async with process(server_command(rank, port, context), stdout=log, VLLM_API_KEY=key) as child:

            async def ready_then_run():
                async with asyncio.timeout(int(os.getenv("E3_STARTUP_SECONDS", "1200"))):
                    await readiness(port, model, key, check_auth=True)
                print(model, "authenticated and healthy", flush=True)
                return await work()

            return await supervise(ready_then_run(), child.wait())
