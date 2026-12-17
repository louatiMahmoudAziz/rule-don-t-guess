"""A persistent, isolated Python process for the CodeAct-style agent.

Isolation: separate process (python -I -B), working directory = a fresh empty folder, environment
with no credentials (only what Windows/Python need to start), and an audit-hook policy in the worker
that refuses network sockets, process creation, ctypes, and file access outside that folder
(read-only access to the Python installation is allowed so imports work). Each execution has a
time limit; on timeout the process is killed and restarted, and the agent is told its variables
were lost.
"""
from __future__ import annotations
import json, os, queue, shutil, subprocess, sys, tempfile, threading
from pathlib import Path

WORKER = Path(__file__).with_name("sandbox_worker.py")
MARK = "@@SANDBOX_RESULT@@"
# The base interpreter, not a virtual-environment launcher: on Windows a venv's python.exe starts a
# child process, which killing the launcher would not stop. The sandbox needs only the standard library.
PYTHON = getattr(sys, "_base_executable", None) or sys.executable
KEEP_ENV = ("SYSTEMROOT", "SystemRoot", "WINDIR", "COMSPEC", "PATHEXT", "LANG", "LC_ALL")


class Sandbox:
    def __init__(self, exec_timeout_s: float = 120.0):
        self.exec_timeout_s = exec_timeout_s
        self.dir = tempfile.mkdtemp(prefix="codeact_sandbox_")
        self.restarts = 0
        self._start()

    def _start(self):
        env = {k: os.environ[k] for k in KEEP_ENV if k in os.environ}
        env.update({"PYTHONIOENCODING": "utf-8", "TMP": self.dir, "TEMP": self.dir, "TMPDIR": self.dir, "HOME": self.dir})
        self.proc = subprocess.Popen([PYTHON, "-I", "-B", str(WORKER), self.dir], cwd=self.dir, env=env,
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                     text=True, encoding="utf-8", bufsize=1)
        self.q: queue.Queue = queue.Queue()
        threading.Thread(target=self._pump, args=(self.proc, self.q), daemon=True).start()

    @staticmethod
    def _pump(proc, q):
        for line in proc.stdout:
            q.put(line)
        q.put(None)

    def run(self, code: str) -> dict:
        """Returns {"stdout", "stderr", "timed_out", "restarted"}."""
        stray = []
        try:
            self.proc.stdin.write(json.dumps({"code": code}) + "\n"); self.proc.stdin.flush()
        except (BrokenPipeError, OSError):
            self._restart()
            return {"stdout": "", "stderr": "sandbox: the Python process had exited; it was restarted and all variables were lost.",
                    "timed_out": False, "restarted": True}
        while True:
            try:
                line = self.q.get(timeout=self.exec_timeout_s)
            except queue.Empty:
                self._restart()
                return {"stdout": "".join(stray), "stderr": f"sandbox: execution exceeded {self.exec_timeout_s:.0f} s and was "
                        "stopped; the Python process was restarted and all variables were lost.", "timed_out": True, "restarted": True}
            if line is None:
                self._restart()
                return {"stdout": "".join(stray), "stderr": "sandbox: the Python process exited; it was restarted and all variables were lost.",
                        "timed_out": False, "restarted": True}
            if line.startswith(MARK):
                r = json.loads(line[len(MARK):])
                r["stdout"] = "".join(stray) + r["stdout"]
                return {**r, "timed_out": False, "restarted": False}
            stray.append(line)

    def _restart(self):
        self.restarts += 1
        try:
            self.proc.kill()
        except Exception:
            pass
        self._start()

    def close(self):
        try:
            self.proc.kill()
        except Exception:
            pass
        shutil.rmtree(self.dir, ignore_errors=True)
