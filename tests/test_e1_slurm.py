"""Exercise the Slurm wrapper with stand-ins for both Python and vLLM, without any network."""

import os
from pathlib import Path
import shutil
import subprocess

import pytest


@pytest.mark.parametrize("runner_status", [0, 7])
def test_single_allocation_and_cleanup(tmp_path, runner_status):
    bash = shutil.which("bash")
    if os.name == "nt":
        git_bash = Path(os.environ["ProgramFiles"]) / "Git/bin/bash.exe"
        bash = str(git_bash) if git_bash.exists() else None
    if not bash:
        pytest.skip("Slurm launcher test requires Bash")

    root = Path(__file__).resolve().parents[1]
    shutil.copyfile(root / "slurm/e1.slurm", tmp_path / "e1.slurm")
    (tmp_path / "e1").mkdir()
    (tmp_path / "e1/__main__.py").touch()
    bin_dir = tmp_path / "venv/bin"
    bin_dir.mkdir(parents=True)
    stubs = {
        "python": """#!/usr/bin/env bash
set -eu
case "$1" in
  -c) echo placeholder ;;
  -m) [[ "$2 $3" == 'e1 --check' ]] && touch preflight ;;
  -)  cat >/dev/null
      [[ "$2 $3" == 'http://127.0.0.1:8123/v1/models test-model' ]]
      [[ -n "$E1_API_KEY" && "$E1_API_KEY" == "$VLLM_API_KEY" ]]
      for i in {1..30}; do [[ ! -f serving ]] || exit 0; sleep 0.1; done
      exit 1 ;;
  -u) [[ -f serving && ! -f stopped ]]
      echo "$@" > runner-args
      exit "$RUNNER_STATUS" ;;
  *) exit 2 ;;
esac
""",
        "vllm": """#!/usr/bin/env bash
set -eu
[[ -f preflight ]]
trap 'touch stopped; exit 0' TERM
echo "$@" > server-args
touch serving
for i in {1..100}; do sleep 0.1; done
exit 1
""",
    }
    for name, script in stubs.items():
        path = bin_dir / name
        path.write_text(script, newline="\n")
        path.chmod(0o755)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("E1_", "SLURM_"))}
    env.update(
        SLURM_JOB_ID="test",
        SLURM_SUBMIT_DIR=".",
        E1_VENV="./venv",
        E1_PROJECT_DIR=".",
        E1_MODEL_SOURCE="local-snapshot",
        E1_MODEL_ID="test-model",
        E1_PORT="8123",
        E1_STARTUP_SECONDS="4",
        RUNNER_STATUS=str(runner_status),
    )
    result = subprocess.run(
        [bash, "e1.slurm"], cwd=tmp_path, env=env, text=True, capture_output=True, timeout=25
    )
    assert result.returncode == runner_status, result.stderr
    assert (tmp_path / "stopped").exists()
    server = (tmp_path / "server-args").read_text()
    assert "serve local-snapshot --served-model-name test-model --host 127.0.0.1 --port 8123" in server
    runner = (tmp_path / "runner-args").read_text()
    assert "--out ./experiments/e1-16k" in runner
    assert "--endpoint http://127.0.0.1:8123/v1/chat/completions --model test-model" in runner
    assert "--seeds 101 202 303" in runner and "--disable-thinking" in runner
