"""A per-allocation mutual TLS link. Both vLLM ports stay on loopback."""

from __future__ import annotations

import asyncio
from contextlib import suppress
import hmac
import os
from pathlib import Path
import ssl
import subprocess
import tempfile

LOCAL = "127.0.0.1"
PEER = "e3-recursive"


def identity(server: bool):
    """Generate a short-lived leaf certificate locally. Publish only its public PEM."""
    name = PEER if server else "e3-root"
    purpose = "serverAuth" if server else "clientAuth"
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER if server else ssl.PROTOCOL_TLS_CLIENT)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_3
    ctx.verify_mode = ssl.CERT_REQUIRED
    with tempfile.TemporaryDirectory(
        prefix="e3-tls-", dir="/tmp" if os.name == "posix" else None
    ) as tmp:
        key, cert, config = (Path(tmp) / n for n in ("key.pem", "cert.pem", "req.cnf"))
        config.write_text(
            "[req]\nprompt=no\ndistinguished_name=dn\nx509_extensions=ext\n"
            f"[dn]\nCN={name}\n[ext]\nsubjectAltName=DNS:{name}\n"
            f"basicConstraints=critical,CA:FALSE\nkeyUsage=critical,digitalSignature\nextendedKeyUsage={purpose}\n",
            encoding="ascii",
        )
        subprocess.run(
            [
                "openssl",
                "req",
                "-x509",
                "-nodes",
                "-days",
                "1",
                "-newkey",
                "ec",
                "-pkeyopt",
                "ec_paramgen_curve:prime256v1",
                "-config",
                str(config),
                "-keyout",
                str(key),
                "-out",
                str(cert),
            ],
            check=True,
            timeout=20,
        )
        ctx.load_cert_chain(cert, key)
        return ctx, cert.read_text(encoding="ascii")


async def close(writer):
    writer.close()
    with suppress(OSError, TimeoutError):
        await asyncio.wait_for(writer.wait_closed(), 3)


async def copy(reader, writer):
    while data := await reader.read(65536):
        writer.write(data)
        await writer.drain()


async def bridge(left, right):
    """E3 uses one request per connection. Never replay, parse or rebuild a response."""
    tasks = [asyncio.create_task(copy(left[0], right[1])), asyncio.create_task(copy(right[0], left[1]))]
    try:
        await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def dial(ctx, address):
    return await asyncio.wait_for(
        asyncio.open_connection(*address, ssl=ctx, server_hostname=PEER, ssl_handshake_timeout=8), 10
    )


async def relay_local(reader, writer, ctx, address, key):
    """Accept the exact private E3 client and health probe headers on the first node."""
    remote = None
    try:
        head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), 5)
        request, *headers = head.split(b"\r\n")
        allowed = (
            b"POST /v1/chat/completions HTTP/1.1",
            b"GET /health HTTP/1.1",
            b"GET /v1/models HTTP/1.1",
        )
        auth = b"Authorization: Bearer " + key.encode("ascii")
        if request not in allowed or not any(hmac.compare_digest(h, auth) for h in headers):
            writer.write(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
            await writer.drain()
            return
        remote = await dial(ctx, address)
        remote[1].write(b"relay\n" + head)
        await remote[1].drain()
        await bridge((reader, writer), remote)
    except (OSError, asyncio.IncompleteReadError, asyncio.LimitOverrunError):
        pass  # Closing the connection surfaces transport failure to the E3 journal.
    finally:
        writer.close()
        if remote:
            await close(remote[1])


async def relay_remote(reader, writer, control, port):
    """Only a mutually authenticated peer can reach this callback."""
    local = None
    try:
        op = await asyncio.wait_for(reader.readline(), 5)
        if op == b"control\n" and not control.done():
            control.set_result((reader, writer))
            writer = None  # The supervisor owns the control channel until E3 exits.
        elif op == b"relay\n" and control.done():
            local = await asyncio.wait_for(asyncio.open_connection(LOCAL, port), 5)
            await bridge((reader, writer), local)
    except (OSError, ValueError):
        pass
    finally:
        if local:
            local[1].close()
        if writer:
            await close(writer)


async def handshake(channel, *, key=None):
    """Provision the job token over TLS and require a bidirectional response before loading."""
    reader, writer = channel
    if key is not None:
        writer.write(b"control\n" + key.encode("ascii") + b"\n")
        await writer.drain()
        if await reader.readline() != b"ready\n":
            raise ConnectionError("Missing TLS preflight acknowledgement")
    else:
        raw = await reader.readline()
        if len(raw) != 65 or not raw.endswith(b"\n"):
            raise ConnectionError("Malformed TLS preflight")
        key = raw[:-1].decode("ascii")
        if len(bytes.fromhex(key)) != 32:
            raise ConnectionError("Malformed job key")
        writer.write(b"ready\n")
        await writer.drain()
    return key
