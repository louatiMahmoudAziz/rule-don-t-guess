"""Isolated Python worker for the CodeAct-style agent. Started by sandbox.py as
    python -I sandbox_worker.py <sandbox_dir>
with an environment that holds no credentials. Before running any model-written code it installs
an audit hook (PEP 578) that refuses: network sockets, starting processes, loading native libraries
through ctypes, and any file access outside <sandbox_dir> except read-only access to the Python
installation (needed for imports). Protocol: one JSON object per line on stdin {"code": str};
one result line on stdout prefixed with MARK. Variables persist between calls.

This is a Python-level sandbox, not an operating-system one; see COMPARISON.md.
"""
import contextlib, io, json, os, sys, traceback

MARK = "@@SANDBOX_RESULT@@"
_norm = lambda p: os.path.normcase(os.path.realpath(p))      # case-insensitive paths on Windows
BOX = _norm(sys.argv[1])
READ_ROOTS = sorted({_norm(p) for p in (sys.prefix, sys.base_prefix, sys.exec_prefix,
                                                   *[p for p in sys.path if p and os.path.isdir(p)])})
os.chdir(BOX)
_out = sys.__stdout__


def _inside(path, roots):
    p = _norm(path)
    return any(p == r or p.startswith(r.rstrip(os.sep) + os.sep) for r in roots)


BLOCKED_PREFIXES = ("socket.", "subprocess.", "os.system", "os.exec", "os.spawn", "os.posix_spawn", "os.fork",
                    "os.forkpty", "os.startfile", "os.kill", "ctypes.", "_winapi.", "winreg.", "urllib.", "http.",
                    "ftplib.", "smtplib.", "telnetlib.", "nntplib.", "poplib.", "imaplib.", "webbrowser.", "pty.")
PATH_EVENTS = {"os.remove", "os.rename", "os.rmdir", "os.mkdir", "os.chmod", "os.chown", "os.link", "os.symlink",
               "os.truncate", "os.utime", "shutil.rmtree", "shutil.copyfile", "shutil.move", "os.chdir"}
READ_EVENTS = {"os.listdir", "os.scandir", "glob.glob"}


def hook(event, args):
    if event.startswith(BLOCKED_PREFIXES):
        raise PermissionError(f"sandbox: '{event}' is not allowed")
    if event == "open":
        path = args[0]
        mode = args[1] if len(args) > 1 else None
        flags = args[2] if len(args) > 2 and isinstance(args[2], int) else 0
        if isinstance(path, int):
            return
        path = os.fsdecode(path)
        if _inside(path, [BOX]):
            return
        writes = (isinstance(mode, str) and any(c in mode for c in "wax+")) or \
                 bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC))
        if not writes and _inside(path, READ_ROOTS):
            return
        raise PermissionError(f"sandbox: file access outside the sandbox is not allowed ({path})")
    if event in PATH_EVENTS:
        for a in args:
            if isinstance(a, (str, bytes, os.PathLike)) and not _inside(os.fsdecode(a), [BOX]):
                raise PermissionError(f"sandbox: '{event}' outside the sandbox is not allowed")
    if event in READ_EVENTS:
        a = args[0] if args else "."
        if isinstance(a, (str, bytes, os.PathLike)) and not (_inside(os.fsdecode(a), [BOX]) or _inside(os.fsdecode(a), READ_ROOTS)):
            raise PermissionError(f"sandbox: '{event}' outside the sandbox is not allowed")


import json as _json, traceback as _tb      # noqa: E401  (preloaded before the hook is active)
sys.addaudithook(hook)
NS = {"__name__": "__sandbox__"}
for line in sys.stdin:
    try:
        code = _json.loads(line)["code"]
    except Exception:
        continue
    buf_out, buf_err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(buf_out), contextlib.redirect_stderr(buf_err):
        try:
            exec(compile(code, "<run_python>", "exec"), NS)
        except BaseException:
            buf_err.write(_tb.format_exc(limit=5))
    _out.write(MARK + _json.dumps({"stdout": buf_out.getvalue(), "stderr": buf_err.getvalue()}) + "\n")
    _out.flush()
