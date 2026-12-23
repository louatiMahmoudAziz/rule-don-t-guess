"""Real TLS and HTTP over loopback, with disposable mock servers and no model imports."""

import asyncio
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import shutil
import ssl
import subprocess
import sys

import pytest

from e3.audit import read_attempts
from e3.calls import preset
from e3_cluster import launch, link, runtime
from e3_cluster.__main__ import allocation, options


SERVER = r"""
import json, sys, os
from http.server import BaseHTTPRequestHandler,HTTPServer
model,port=sys.argv[1:]
secret=os.environ["VLLM_API_KEY"]
assert "E3_API_KEY" not in os.environ and secret not in str(sys.argv)
class Handler(BaseHTTPRequestHandler):
    def send(self,body,status=200):
        raw=json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Length",str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)
    def do_GET(self):
        if self.headers.get("Authorization")!="Bearer "+secret:
            return self.send({},401)
        self.send({"data":[{"id":model}]} if self.path=="/v1/models" else {})
    def do_POST(self):
        assert self.headers["Authorization"]=="Bearer "+secret
        data=json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert data["model"]==model
        self.send(dict(model=model,usage=dict(prompt_tokens=10,completion_tokens=5),
            choices=[dict(finish_reason="stop",message=dict(content=model+"@"+str(data["seed"])))]))
HTTPServer(("127.0.0.1",int(port)),Handler).serve_forever()
"""

# Keep E3's actual HTTP, budgets, seeds, traces and pricing. Stub the REPL probe and controller.
RUNNER = r"""
import sys,os,json
from dataclasses import asdict,replace
from pathlib import Path
from e3.calls import Calls,preset
def arg(flag):
    return sys.argv[sys.argv.index(flag)+1]
assert "VLLM_API_KEY" not in os.environ
if "--probe" in sys.argv:
    assert "E3_API_KEY" not in os.environ
    sys.exit(0)
assert os.environ["E3_API_KEY"] not in str(sys.argv)
cfg=replace(preset(arg("--variant")),root_port=int(arg("--root-port")),
            recursive_port=int(arg("--recursive-port")))
out=Path(arg("--out"))
out.mkdir()
(out/"protocol.json").write_text(json.dumps(dict(experiment="E3",settings=asdict(cfg),job="77")))
with (out/"q02.jsonl").open("x") as trace:
    client=Calls(cfg,trace)
    assert client.completion([dict(role="user",content="root")])=="Qwen3-32B@101"
    assert client.recursive("leaf"*40000)=="Qwen3-4B@102"
sys.exit(int(os.environ.get("TEST_EXIT","0")))
"""


@pytest.fixture
def env(tmp_path, monkeypatch):
    logs = tmp_path / "logs"
    logs.mkdir(mode=0o700)
    config = dict(
        SLURM_JOB_ID="77",
        SLURM_JOB_PARTITION="short-gpu",
        SLURM_JOB_NUM_NODES="2",
        SLURM_NTASKS="2",
        SLURM_PROCID="0",
        SLURM_NODEID="0",
        SLURM_LOCALID="0",
        SLURMD_NODENAME="nodeA",
        E3_FIRST_NODE="nodeA",
        E3_SECOND_NODE="nodeB",
        E3_VLLM_VERSION="0.24.0",
        E3_DATA_DIR="data",
        E3_OUT=str(tmp_path / "run"),
        E3_ROOT_PATH="/models/Qwen3-32B",
        E3_RECURSIVE_PATH="/models/Qwen3-4B",
        E3_STARTUP_SECONDS="15",
        E3_VENV="/project/.venv",
        CUDA_VISIBLE_DEVICES="0",
    )
    for key, value in config.items():
        monkeypatch.setenv(key, value)
    return config


@pytest.mark.parametrize("variant", ["pilot", "relaxed", "paper-adapted"])
def test_original_cli_and_limits(env, variant):
    v, check, args = options([variant])
    assert v == variant and not check and not args
    cmd = runtime.runner_command(variant, args, (8001, 8002), 32768)
    assert cmd[1:4] == ["-u", "-m", "e3"]
    assert cmd[4:] == [
        "--variant",
        variant,
        "--data",
        "data",
        "--out",
        env["E3_OUT"],
        "--root",
        "Qwen3-32B",
        "--recursive",
        "Qwen3-4B",
        "--root-port",
        "8001",
        "--recursive-port",
        "8002",
        "--context-limit",
        "32768",
    ]
    assert options([variant, "--seed", "111", "--preflight"]) == (variant, True, ["--seed", "111"])
    for rank, model in enumerate(runtime.MODELS):
        server = runtime.server_command(rank, 8111, 32768)
        assert server[1:] == [
            "serve",
            "/models/" + model,
            "--served-model-name",
            model,
            "--host",
            "127.0.0.1",
            "--port",
            "8111",
            "--dtype",
            "bfloat16",
            "--max-model-len",
            "32768",
            "--generation-config",
            "vllm",
            "--max-num-seqs",
            "1",
        ]


def test_allocation_and_ports(env):
    assert allocation(env) == (0, "nodeA", "0")
    assert allocation(dict(env, SLURMD_NODENAME="nodeB", SLURM_PROCID="1", SLURM_NODEID="1")) == (
        1,
        "nodeB",
        "0",
    )
    for mismatch in (
        dict(SLURM_JOB_ID=""),
        dict(SLURM_JOB_NUM_NODES="1"),
        dict(CUDA_VISIBLE_DEVICES="0,1"),
        dict(SLURMD_NODENAME="nodeB"),
        dict(E3_SECOND_NODE="nodeA"),
        dict(SLURM_LOCALID="1"),
    ):
        with pytest.raises(ValueError):
            allocation({**env, **mismatch})
    with pytest.raises(SystemExit):
        options(["pilot", "--recursive-port", "4444"])


def test_health_fails_closed(monkeypatch):
    def mock(replies):
        replies = iter(replies)
        monkeypatch.setattr(runtime, "get", lambda *_: next(replies))

    mock([(200, b"")])
    with pytest.raises(RuntimeError, match="authentication"):
        runtime.healthy(11, "Qwen3-4B", "key", check_auth=True)
    mock([(401, b""), (200, b""), (200, b'{"data":[{"id":"wrong"}]}')])
    with pytest.raises(RuntimeError, match="unexpected"):
        runtime.healthy(11, "Qwen3-4B", "key", check_auth=True)
    mock([(503, b"")])
    assert not runtime.healthy(11, "Qwen3-4B", "key")


@pytest.mark.skipif(not shutil.which("openssl"), reason="OpenSSL CLI required")
@pytest.mark.parametrize("preflight,code", [(True, 0), (False, 0), (False, 2)])
def test_two_supervisors(tmp_path, env, monkeypatch, preflight, code):
    logs = tmp_path / "logs"
    out = tmp_path / "run"
    calls = []
    original = runtime.runner_command
    job_key = "a2" * 32
    monkeypatch.setattr(launch.secrets, "token_hex", lambda _: job_key)
    monkeypatch.setenv("TEST_EXIT", str(code))

    def fake_server(rank, port, context):
        calls.append(rank)
        return [sys.executable, "-u", "-c", SERVER, runtime.MODELS[rank], str(port)]

    monkeypatch.setattr(runtime, "server_command", fake_server)
    monkeypatch.setattr(
        runtime, "runner_command", lambda *a: [sys.executable, "-c", RUNNER, *original(*a)[4:]]
    )

    async def simulate():
        info = [
            launch.describe(i, node, "0", launch.free_port())
            for i, node in enumerate(("nodeA", "nodeB"))
        ]
        client, pub = link.identity(False)
        server, cert = link.identity(True)
        async with asyncio.timeout(35):
            results = await asyncio.gather(
                launch.leader(logs, info[0], client, pub, 32768, "relaxed", [], preflight),
                launch.recursive(logs, info[1], server, cert, link.LOCAL, 32768),
            )
        assert results == [code, 0]
        for item in info:
            with pytest.raises(OSError):
                await asyncio.open_connection(link.LOCAL, item["vllm_port"])

    asyncio.run(simulate())
    assert all(
        job_key.encode() not in path.read_bytes() and b"BEGIN PRIVATE KEY" not in path.read_bytes()
        for path in tmp_path.rglob("*")
        if path.is_file()
    )
    if preflight:
        assert not calls and not out.exists()
        assert json.loads((logs / "deployment.json").read_bytes())["preflight_only"]
        return
    assert sorted(calls) == [0, 1]
    meta = json.loads((out / "deployment.json").read_bytes())
    assert meta["topology"] == "two-node" and meta["controller"] == "nodeA"
    assert meta["recursive"]["node"] == "nodeB"
    raw = (out / "protocol.json").read_bytes()
    assert meta["protocol_sha256"] == hashlib.sha256(raw).hexdigest()
    assert json.loads(raw)["settings"] == dict(
        asdict(preset("relaxed")),
        root_port=meta["root"]["vllm_port"],
        recursive_port=meta["transport"]["local_proxy_port"],
    )
    attempts = list(read_attempts(out / "q02.jsonl"))
    assert [a["normalized_cost"] for a in attempts] == [4250, 490]
    assert [a["role"] for a in attempts] == ["root", "recursive"]


@pytest.mark.skipif(not shutil.which("openssl"), reason="OpenSSL CLI required")
def test_tls_rejects_other_jobs_and_missing_client_cert():
    async def verify():
        client, public = link.identity(False)
        server, cert = link.identity(True)
        server.load_verify_locations(cadata=public)
        client.load_verify_locations(cadata=link.identity(True)[1])
        no_client = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        other_job, _ = link.identity(False)
        accepted = []

        async def handler(reader, writer):
            accepted.append(True)
            writer.close()

        listener = await asyncio.start_server(handler, link.LOCAL, 0, ssl=server)
        async with listener:
            address = listener.sockets[0].getsockname()
            with pytest.raises(ssl.SSLCertVerificationError):
                await link.dial(client, address)
            for ctx in (no_client, other_job):
                ctx.load_verify_locations(cadata=cert)
                try:
                    reader, writer = await link.dial(ctx, address)
                    try:
                        assert await asyncio.wait_for(reader.read(1), 3) == b""
                    finally:
                        await link.close(writer)
                except (ssl.SSLError, ConnectionError):
                    pass
            assert not accepted

    asyncio.run(verify())


def test_peer_failure_cancels_child():
    async def scenario():
        async with runtime.process([sys.executable, "-c", "import time; time.sleep(99)"]) as child:
            with pytest.raises(RuntimeError, match="peer exited"):
                await runtime.supervise(child.wait(), asyncio.sleep(0))
        assert child.returncode is not None

    asyncio.run(scenario())


def test_slurm_wrapper(tmp_path):
    bash = shutil.which("bash")
    if os.name == "nt":
        exe = Path(os.environ["ProgramFiles"]) / "Git/bin/bash.exe"
        bash = str(exe) if exe.exists() else None
    if not bash:
        pytest.skip("Bash required")
    path = Path(__file__).resolve().parents[1] / "slurm/e3-two-node.slurm"
    for flag in (
        "--nodes=2",
        "--ntasks-per-node=1",
        "--gpus-per-node=nvidia_h100_nvl:1",
        "--partition=short-gpu",
        "--time=04:00:00",
    ):
        assert "#SBATCH " + flag in path.read_text()
    shutil.copyfile(path, tmp_path / "pair.slurm")
    for name, cmd in (("scontrol", "printf 'nodeA\\nnodeB\\n'"), ("srun", 'echo "$@" > step; exit 3')):
        stub = tmp_path / name
        stub.write_text("#!/usr/bin/env bash\n" + cmd + "\n", newline="\n")
        stub.chmod(0o755)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("SLURM", "E3_"))}
    env.update(
        SLURM_SUBMIT_DIR=".",
        SLURM_JOB_PARTITION="short-gpu",
        SLURM_JOB_NUM_NODES="2",
        SLURM_JOB_NODELIST="node[AB]",
        SLURMD_NODENAME="nodeA",
        E3_PROJECT_DIR=".",
    )

    def run(*args):
        return subprocess.run(
            [bash, "-c", 'export PATH="$PWD:$PATH"; source pair.slurm "$@"', "test", *args],
            cwd=tmp_path,
            env=env,
            text=True,
            capture_output=True,
            timeout=15,
        )

    assert run().returncode != 0
    env["SLURM_JOB_ID"] = "77"
    assert run("bad").returncode != 0
    assert not (tmp_path / "step").exists()
    for v in ("pilot", "relaxed", "paper-adapted"):
        result = run(v, "--preflight")
        assert result.returncode == 3, result.stderr
        cmd = (tmp_path / "step").read_text()
        assert "--kill-on-bad-exit=1" in cmd and f"-m e3_cluster {v} --preflight" in cmd
