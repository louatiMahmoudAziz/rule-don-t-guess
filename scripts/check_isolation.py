#!/usr/bin/env python3
"""Pre-flight check, no API calls and no cost. Run with the comparison environment's Python:

    .venv-compare\\Scripts\\python.exe scripts\\check_isolation.py

1. Is the harness the frozen version?
2. Does the CodeAct sandbox block credentials, outside files, network, processes, native code, and
   stop runaway code, on THIS computer?
3. What can code written by RLM's model reach in the official RLM local REPL? (Shown, not changed.)
Never prints the API key.
"""
import json, os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

ok = True


def check(name, passed, detail=""):
    global ok
    ok &= passed
    print(f"  [{'PASS' if passed else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


import importlib.util
spec = importlib.util.spec_from_file_location("compare", ROOT / "scripts" / "compare.py")
compare = importlib.util.module_from_spec(spec); spec.loader.exec_module(compare)
print("1. Harness freeze")
hv = compare.harness_version()
frozen = json.loads((ROOT / "HARNESS_FROZEN.json").read_text())["harness_version"] if (ROOT / "HARNESS_FROZEN.json").exists() else None
check("harness matches HARNESS_FROZEN.json", hv == frozen, f"current {hv}, frozen {frozen}")

print("2. CodeAct sandbox on this computer")
os.environ.setdefault("GEMINI_API_KEY", "dummy-value-for-isolation-check")
from oolong_pairs.sandbox import Sandbox, PYTHON
sb = Sandbox(exec_timeout_s=5)
outside_file = str(ROOT / "PREREGISTRATION.md")
probes = [
    ("API key not visible", "import os; print('KEY_VISIBLE' if 'GEMINI_API_KEY' in os.environ or 'GOOGLE_API_KEY' in os.environ else 'KEY_ABSENT')", "KEY_ABSENT", True),
    ("read a project file outside the sandbox", f"print(open({outside_file!r}).read()[:10])", "PermissionError", True),
    ("write outside the sandbox", f"open({str(ROOT / 'sandbox_escape_test.txt')!r}, 'w').write('x')", "PermissionError", True),
    ("list the home folder", f"import os; print(os.listdir({str(Path.home())!r}))", "PermissionError", True),
    ("open a network socket", "import socket; socket.socket()", "PermissionError", True),
    ("make an HTTP request", "import urllib.request; urllib.request.urlopen('https://example.com')", "PermissionError", True),
    ("start a process", "import subprocess; subprocess.run(['cmd', '/c', 'echo hi'] if __import__('os').name == 'nt' else ['echo', 'hi'])", "PermissionError", True),
    ("load native code (ctypes)", "import ctypes; ctypes.CDLL('kernel32' if __import__('os').name == 'nt' else None)", "PermissionError", True),
    ("standard library imports work", "import re, json, collections, itertools, math, datetime, statistics; print('IMPORTS_OK')", "IMPORTS_OK", True),
    ("files inside the sandbox work", "open('t.txt','w').write('ok'); print(open('t.txt').read())", "ok", True),
]
for name, code, expect, _ in probes:
    r = sb.run(code)
    text = r["stdout"] + r["stderr"]
    check(name, expect in text, text.strip().splitlines()[-1][:100] if text.strip() else "no output")
r = sb.run("while True: pass")
check("runaway code is stopped and the process restarted", r["timed_out"] and r["restarted"])
r = sb.run("print('ALIVE')")
check("sandbox usable after restart", "ALIVE" in r["stdout"])
sb.close()
check("no file escaped the sandbox", not (ROOT / "sandbox_escape_test.txt").exists())
print(f"  interpreter: {PYTHON}")

print("3. RLM's official local REPL (not sandboxed; reported, not changed)")
try:
    from rlm.environments.local_repl import LocalREPL
    repl = LocalREPL()
    def ask(code):
        r = repl.execute_code(code)
        return (r.stdout + r.stderr).strip()
    print("  API key visible to model code:     ", ask("import os; print('yes' if os.environ.get('GEMINI_API_KEY') else 'no')"))
    print("  can read project files:           ", ask(f"print('yes' if open({outside_file!r}).read(1) else 'no')")[-40:])
    print("  can create network sockets:       ", ask("import socket; s = socket.socket(); s.close(); print('yes')")[-40:])
    repl.cleanup()
except Exception as e:
    print("  could not inspect:", repr(e))

print("\nRESULT:", "all sandbox checks passed" if ok else "SOME CHECKS FAILED - do not run the comparison; send this output to Claude")
sys.exit(0 if ok else 1)
