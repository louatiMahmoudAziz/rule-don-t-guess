"""Run both launchers against disposable stub executables. No requests or GPUs."""

import os
from pathlib import Path
import shutil
import subprocess

import pytest


@pytest.mark.parametrize("probe_status", [0, 3])
def test_e3_pair_and_preflight(tmp_path, probe_status):
    bash = shutil.which("bash")
    if os.name == "nt":
        git_bash = Path(os.environ["ProgramFiles"]) / "Git/bin/bash.exe"
        bash = str(git_bash) if git_bash.exists() else None
    if not bash:
        pytest.skip("Bash required")
    root = Path(__file__).resolve().parents[1]
    for script in ("e3.slurm", "e3-preflight.slurm"):
        shutil.copyfile(root / "slurm" / script, tmp_path / script)
    for model in ("Qwen3-32B", "Qwen3-4B"):
        directory = tmp_path / "models" / model
        directory.mkdir(parents=True)
        (directory / "config.json").touch()
    for name, stub in {
        ".venv/bin/python": "echo 0.24.0",
        ".venv-e3/bin/python": """
case "$1" in
    -c) echo fake ;;
    -m) [[ "$2 $3" == 'e3 --probe' ]]; echo "$@" >> probes; exit "$PROBE_STATUS" ;;
    -u) echo "$@" > runner; exit 0 ;;
    -) cat >/dev/null
       if [[ "$#" == 1 ]]; then echo "8111 8112"; exit; fi
       for i in {1..50}; do
         if [[ -e serving-4 && -e serving-7 ]]; then exit 0; fi
         sleep 0.1
       done
       exit 1 ;;
    *) exit 10 ;;
esac""",
        ".venv/bin/vllm": """
trap 'touch "stopped-$CUDA_VISIBLE_DEVICES"; exit 0' TERM
echo "$@" > "serving-$CUDA_VISIBLE_DEVICES"
for i in {1..120}; do sleep 0.1; done
exit 1""",
    }.items():
        file = tmp_path / name
        file.parent.mkdir(exist_ok=True, parents=True)
        file.write_text("#!/usr/bin/env bash\nset -eu\n" + stub + "\n", newline="\n")
        file.chmod(0o755)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("E3_", "SLURM"))}
    env.update(
        SLURM_SUBMIT_DIR=".",
        E3_PROJECT_DIR=".",
        CUDA_VISIBLE_DEVICES="4,7",
        PROBE_STATUS=str(probe_status),
        E3_STARTUP_SECONDS="5",
    )
    kwargs = dict(cwd=tmp_path, env=env, capture_output=True, text=True, timeout=25)
    assert subprocess.run([bash, "e3.slurm"], **kwargs).returncode != 0
    env.update(SLURM_JOB_ID="42", SLURMD_NODENAME="fake")
    assert subprocess.run([bash, "e3-preflight.slurm"], **kwargs).returncode == probe_status
    result = subprocess.run([bash, "e3.slurm", "relaxed", "--iterations", "7"], **kwargs)
    assert result.returncode == probe_status, result.stderr
    if probe_status:
        assert not list(tmp_path.glob("serving-*"))
        return
    assert "--served-model-name Qwen3-32B" in (tmp_path / "serving-4").read_text()
    assert "--served-model-name Qwen3-4B" in (tmp_path / "serving-7").read_text()
    assert len(list(tmp_path.glob("stopped-*"))) == 2
    command = (tmp_path / "runner").read_text()
    assert "--root-port 8111 --recursive-port 8112" in command
    assert "--iterations 7" in command and "--variant relaxed" in command
