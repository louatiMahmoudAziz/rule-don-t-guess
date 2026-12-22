"""Standalone Linux worker. Install kernel restrictions before reading any task data."""

import contextlib
import ctypes
import errno
import io
import json
import os
import socket
import sys
import traceback


def isolate():
    if sys.platform != "linux" or not sys.flags.isolated or not sys.flags.no_site or os.geteuid() == 0:
        raise RuntimeError("Requires isolated, non-root Linux Python")
    import resource
    import importlib

    for name in (
        "math statistics re collections collections.abc itertools functools operator string "
        "datetime csv random bisect heapq decimal fractions typing pprint textwrap ast copy json"
    ).split():
        importlib.import_module(name)
    for key, value in (
        (resource.RLIMIT_CORE, 0),
        (resource.RLIMIT_FSIZE, 0),
        (resource.RLIMIT_NPROC, 0),
        (resource.RLIMIT_NOFILE, 16),
        (resource.RLIMIT_AS, int(sys.argv[1]) * 1024**2),
        (resource.RLIMIT_CPU, int(sys.argv[2])),
    ):
        resource.setrlimit(key, (value, value))
    if ctypes.CDLL(None).prctl(38, 1, 0, 0, 0) != 0:  # PR_SET_NO_NEW_PRIVS
        raise RuntimeError("Cannot set no_new_privs")
    lib = ctypes.CDLL("libseccomp.so.2")
    lib.seccomp_init.restype = ctypes.c_void_p
    ctx = ctypes.c_void_p(lib.seccomp_init(0x00050000 | errno.EPERM))
    if not ctx:
        raise RuntimeError("seccomp_init failed")
    for name in (
        "read write close brk mmap mremap munmap madvise futex clock_gettime getpid "
        "gettid rt_sigreturn rt_sigprocmask sigaltstack exit exit_group"
    ).split():
        nr = lib.seccomp_syscall_resolve_name(name.encode())
        if nr < 0 or lib.seccomp_rule_add(ctx, 0x7FFF0000, nr, 0) != 0:  # SCMP_ACT_ALLOW
            raise RuntimeError("seccomp rule failed")
    if lib.seccomp_load(ctx) != 0:
        raise RuntimeError("Cannot load seccomp policy")
    for probe in (lambda: os.open("/etc/passwd", os.O_RDONLY), socket.socket):
        try:
            probe()
        except PermissionError:
            continue
        raise RuntimeError("Isolation self-test failed")


def send(**data):
    sys.__stdout__.write(json.dumps(data) + "\n")
    sys.__stdout__.flush()


def receive():
    return json.loads(sys.__stdin__.readline())


def query(prompt, model=None):
    if not isinstance(prompt, str):
        raise TypeError("Expected a text prompt")
    send(op="recursive", prompt=prompt, model=model)
    return receive()["text"]


def batch(prompts, model=None):
    if not isinstance(prompts, list):
        raise TypeError("Expected a list of prompts")
    return [query(p, model) for p in prompts]


def main():
    isolate()
    send(op="isolated")
    context = receive()["context"]
    scope = dict(
        context=context,
        llm_query=query,
        llm_query_batched=batch,
        rlm_query=query,
        rlm_query_batched=batch,
        answer=dict(ready=False, content=""),
    )
    scope["SHOW_VARS"] = lambda: str(sorted(k for k in scope if not k.startswith("_")))
    send(op="ready")
    while True:
        command = receive()
        out, err = io.StringIO(), io.StringIO()
        final = partial = None
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                if "variable" in command:
                    final = str(scope[command["variable"]])
                else:
                    exec(compile(command["code"], "<repl>", "exec"), scope, scope)
            except BaseException:
                traceback.print_exc(file=err)
            answer = scope.get("answer")
            if isinstance(answer, dict):
                partial = str(answer.get("content", ""))
                if answer.get("ready") is True and "variable" not in command:
                    final = partial
            variables = [
                k
                for k, v in scope.items()
                if not k.startswith("_") and isinstance(v, (str, int, float, bool, list, dict, tuple))
            ]
        send(
            op="result",
            stdout=out.getvalue(),
            stderr=err.getvalue(),
            variables=variables,
            final=final,
            partial=partial,
        )


if __name__ == "__main__":
    main()
