"""Use fake vLLM and runner executables. No ports, subprocess REPL or GPUs."""

import os
from pathlib import Path
import shutil
import subprocess
import pytest


@pytest.mark.parametrize(
    "script,args,devices,model",
    [
        ("e2", ["--cache", "previous"], "4", "Qwen3-32B"),
        ("e4", ["forced-qa"], "4", "Qwen3-32B"),
        ("e5", ["codeact"], "4", "Qwen3-32B"),
        ("e5", ["codeact", "--diagnostic-query", "1", "--request-seconds", "2000"], "4", "Qwen3-32B"),
        ("e5", ["direct", "--retry-failed", "previous"], "4", "Qwen3-32B"),
        ("e5", ["cheap-cache"], "4", "Qwen3-4B"),
        ("e5-rlm", ["--reuse", "previous"], "4,7", "Qwen3-32B"),
        ("e6", ["cheap-only"], "4", "Qwen3-4B"),
        ("e6", ["strong-only"], "4", "Qwen3-32B"),
        ("e6", ["ours-10", "--cache", "cheap"], "4", "Qwen3-32B"),
        ("e6", ["ours-full", "--cache", "cheap"], "4", "Qwen3-32B"),
        ("e6", ["codeact"], "4", "Qwen3-32B"),
        ("e6", ["codeact", "--diagnostic-query", "4"], "4", "Qwen3-32B"),
        ("e6-rlm", [], "4,7", "Qwen3-32B"),
        ("e7", ["codeact"], "4", "Qwen3-32B"),
        ("e7", ["codeact", "--diagnostic-query", "8", "--diagnostic-repetition", "3"], "4", "Qwen3-32B"),
        ("e7-rlm", [], "4,7", "Qwen3-32B"),
        ("report", ["previous"], "", ""),
    ],
)
def test_launch(tmp_path, script, args, devices, model):
    bash = shutil.which("bash")
    if os.name == "nt":
        exe = Path(os.environ["ProgramFiles"]) / "Git/bin/bash.exe"
        bash = str(exe) if exe.exists() else None
    if not bash:
        pytest.skip("Requires Bash")
    shutil.copytree(Path(__file__).parents[1] / "slurm", tmp_path / "slurm")
    for name in ("Qwen3-32B", "Qwen3-4B"):
        p = tmp_path / "models" / name
        p.mkdir(parents=True)
        (p / "config.json").touch()
    for name, body in {
        ".venv/bin/python": "echo 0.24.0",
        ".venv-e3/bin/python": """
case "$1" in
    -c) echo fake ;;
    -m) echo "$@" > probe; exit "$CHECK" ;;
    -u) echo "$@" > runner; exit 0 ;;
    -) cat >/dev/null
       if [[ "$#" == 1 ]]; then echo "8102 8103"; exit; fi
       for i in {1..50}; do
           if [[ -e server4 && ( "$#" == 3 || -e server7 ) ]]; then exit 0; fi
           sleep 0.1
       done
       exit 1 ;;
    *) exit 2 ;;
esac""",
        ".venv/bin/vllm": """
trap 'touch "done$CUDA_VISIBLE_DEVICES"; exit 0' TERM
echo "$@" > "server$CUDA_VISIBLE_DEVICES"
for i in {1..120}; do sleep 0.1; done
exit 1""",
    }.items():
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text("#!/usr/bin/env bash\nset -eu\n" + body + "\n", newline="\n")
        path.chmod(0o755)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("SLURM", "BASE_"))}
    env.update(SLURM_SUBMIT_DIR=".", BASE_PROJECT_DIR=".", CHECK="0", CUDA_VISIBLE_DEVICES=devices)

    def run():
        return subprocess.run(
            [bash, "slurm/" + script + ".slurm", *args],
            cwd=tmp_path,
            env=env,
            text=True,
            capture_output=True,
            timeout=25,
        )

    assert run().returncode != 0
    env.update(SLURM_JOB_ID="77", SLURMD_NODENAME="fake", CHECK="3")
    assert run().returncode == 3
    assert not (tmp_path / "server4").exists()
    env.update(CHECK="0")
    result = run()
    assert result.returncode == 0, result.stderr
    if not devices:
        assert "-m reporting previous" in (tmp_path / "probe").read_text()
        return
    assert "--probe" in (tmp_path / "probe").read_text()
    actual = (tmp_path / "runner").read_text()
    if args and not args[0].startswith("--"):
        assert "--variant " + args[0] in actual
        assert " ".join(args[1:]) in actual
    else:
        assert " ".join(args) in actual
    window = 40960 if script == "e6" and "codeact" in args else 32768
    assert f"--context-limit {window}" in actual
    assert f"--max-model-len {window}" in (tmp_path / "server4").read_text()
    assert "--root-port 8102 --recursive-port 8103" in actual
    assert "--served-model-name " + model in (tmp_path / "server4").read_text()
    assert ("--tool-call-parser hermes" in (tmp_path / "server4").read_text()) == ("codeact" in args)
    if "7" in devices:
        assert "--served-model-name Qwen3-4B" in (tmp_path / "server7").read_text()
    assert len(list(tmp_path.glob("done*"))) == len(devices.split(","))


@pytest.mark.parametrize("module", ["e2", "e6"])
def test_submit_with_and_without_shared_cache(tmp_path, module):
    bash = shutil.which("bash")
    if os.name == "nt":
        exe = Path(os.environ["ProgramFiles"]) / "Git/bin/bash.exe"
        bash = str(exe) if exe.exists() else None
    if not bash:
        pytest.skip("Bash required")
    source = Path(__file__).parents[1] / f"slurm/submit-{module}.sh"
    shutil.copyfile(source, tmp_path / "submit.sh")
    stub = tmp_path / "sbatch"
    stub.write_text('#!/usr/bin/env bash\necho "$@" >> submissions\necho "42;clipper"\n', newline="\n")
    stub.chmod(0o755)
    env = {k: v for k, v in os.environ.items() if not k.startswith("BASE_")}
    env["BASE_PROJECT_DIR"] = "."

    def submit(*args):
        return subprocess.run(
            [bash, "-c", 'export PATH="$PWD:$PATH"; source submit.sh "$@"', "test", *args],
            env=env,
            cwd=tmp_path,
            timeout=10,
        )

    assert submit().returncode == 0
    assert submit("cached").returncode != 0
    (tmp_path / "cached").mkdir()
    for f in ("cache.json", "shared.jsonl"):
        (tmp_path / "cached" / f).touch()
    assert submit("cached").returncode == 0
    if module == "e6":
        others = ["slurm/e6.slurm strong-only", "slurm/e6.slurm codeact", "slurm/e6-rlm.slurm"]
        assert (tmp_path / "submissions").read_text().splitlines() == [
            "--parsable slurm/e6.slurm cheap-only",
            *[
                f"--dependency=afterok:42 --kill-on-invalid-dep=yes slurm/e6.slurm {v} --cache ./experiments/e6-cheap-only-42"
                for v in ("ours-10", "ours-full")
            ],
            *others,
            "slurm/e6.slurm ours-10 --cache cached",
            "slurm/e6.slurm ours-full --cache cached",
            *others,
        ]
        return
    assert (tmp_path / "submissions").read_text().splitlines() == [
        "--parsable slurm/e5.slurm cheap-cache",
        "--dependency=afterok:42 --kill-on-invalid-dep=yes slurm/e2.slurm --cache ./experiments/e5-cheap-cache-42",
        "slurm/e2.slurm --cache cached",
    ]
