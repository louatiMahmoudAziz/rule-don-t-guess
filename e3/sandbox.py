"""Persistent isolated child with a bounded, timed JSON pipe. Never deserialize Python objects."""

from __future__ import annotations

import json
import os
import select
import subprocess
import sys
import time
from pathlib import Path

from .calls import Limit, emit


class Sandbox:
    def __init__(self, calls, context):
        self.calls, self.context = calls, context
        self.cfg = calls.cfg
        self.partial = None

    def __enter__(self):
        if sys.platform != "linux" or os.geteuid() == 0:
            raise RuntimeError("E3 REPL requires non-root Linux and libseccomp")
        self.process = subprocess.Popen(
            [
                sys.executable,
                "-I",
                "-S",
                "-B",
                "-u",
                str(Path(__file__).with_name("repl_worker.py")),
                str(self.cfg.memory_mb),
                str(self.cfg.repl_seconds * self.cfg.iterations),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
            close_fds=True,
            env={"LC_ALL": "C.UTF-8"},
            cwd="/",
            bufsize=0,
        )
        try:
            self.reader = self.process.stdout.fileno()
            self.writer = self.process.stdin.fileno()
            os.set_blocking(self.writer, False)
            self.end = time.monotonic() + 15
            if self.read() != {"op": "isolated"}:
                raise RuntimeError("REPL isolation missing")
            self.write(dict(context=self.context))
            if self.read() != {"op": "ready"}:
                raise RuntimeError("REPL startup failed")
            return self
        except BaseException:
            self.__exit__()
            raise

    def __exit__(self, *_):
        if self.process.poll() is None:
            self.process.kill()
        self.process.wait()
        self.process.stdin.close()
        self.process.stdout.close()

    def wait(self, write=False):
        timeout = min(self.end - time.monotonic(), self.calls.remaining())
        if timeout <= 0:
            raise Limit("REPL timeout")
        r, w, _ = select.select(
            [] if write else [self.reader], [self.writer] if write else [], [], timeout
        )
        if not r and not w:
            raise Limit("REPL timeout")

    def read(self):
        buf = bytearray()
        while True:
            self.wait()
            chunk = os.read(self.reader, 65536)
            if not chunk:
                raise RuntimeError("REPL exited. Check libseccomp, Linux policy and resource limits")
            buf.extend(chunk)
            if len(buf) > self.cfg.frame_bytes:
                raise Limit("REPL message exceeds byte limit")
            if b"\n" in chunk:
                msg = json.loads(buf)
                if not isinstance(msg, dict):
                    raise ValueError("Invalid REPL message")
                return msg

    def write(self, obj):
        data = memoryview((json.dumps(obj) + "\n").encode())
        if len(data) > self.cfg.frame_bytes:
            raise Limit("Message to REPL exceeds byte limit")
        while data:
            self.wait(True)
            data = data[os.write(self.writer, data) :]

    def exchange(self, **command):
        started = time.monotonic()
        self.end = started + self.cfg.repl_seconds
        emit(self.calls.trace, "repl_start", turn=self.calls.turn, **command)
        self.write(command)
        while True:
            msg = self.read()
            if msg.get("op") == "recursive":
                if not isinstance(msg.get("prompt"), str) or msg.get("model") not in (
                    None,
                    self.cfg.recursive,
                ):
                    raise ValueError("Only the configured recursive model is allowed")
                tick = time.monotonic()
                answer = self.calls.recursive(msg["prompt"])
                self.end += time.monotonic() - tick
                self.write(dict(text=answer))
                continue
            if (
                msg.get("op") != "result"
                or not isinstance(msg.get("variables"), list)
                or not all(isinstance(k, str) for k in msg["variables"])
                or not all(isinstance(msg.get(k), str) for k in ("stdout", "stderr"))
                or any(msg[k] is not None and not isinstance(msg[k], str) for k in ("final", "partial"))
            ):
                raise ValueError("Invalid REPL result")
            self.partial = msg["partial"]
            emit(
                self.calls.trace,
                "repl_result",
                turn=self.calls.turn,
                seconds=time.monotonic() - started,
                result=msg,
            )
            return msg

    def execute_code(self, code):
        from rlm.core.types import REPLResult

        start = time.monotonic()
        msg = self.exchange(code=code)
        return REPLResult(
            stdout=msg["stdout"],
            stderr=msg["stderr"],
            locals=dict.fromkeys(msg["variables"], ""),
            execution_time=time.monotonic() - start,
            final_answer=msg["final"],
        )
