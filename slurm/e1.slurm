#!/usr/bin/env bash
#SBATCH --job-name=oolong-e1
#SBATCH --account=mansours
#SBATCH --partition=gpu
#SBATCH --gpus-per-node=nvidia_h100_nvl:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --signal=B:TERM@90
#SBATCH --output=slurm-e1-%j.out

set -euo pipefail
umask 077
: "${SLURM_JOB_ID:?Submit this script with sbatch from the checkout root}"
cd "${E1_CODE_DIR:-$SLURM_SUBMIT_DIR}"
[[ -f e1/__main__.py ]] || { echo "Submit from the checkout root" >&2; exit 2; }
project="${E1_PROJECT_DIR:-$(dirname "$PWD")}"
venv="${E1_VENV:-$project/.venv}"
export PATH="$venv/bin:$PATH"
python="$venv/bin/python"
vllm="$venv/bin/vllm"
[[ -x "$python" && -x "$vllm" ]] || { echo "Check E1_VENV ($venv)" >&2; exit 2; }
export HF_HOME="${HF_HOME:-$project/cache/huggingface}"
export PYTHONUTF8=1
export E1_MODEL_SOURCE="${E1_MODEL_SOURCE:-Qwen/Qwen3-8B}"
export E1_DTYPE="${E1_DTYPE:-auto}"
export E1_MAX_MODEL_LEN="${E1_MAX_MODEL_LEN:-8192}"
export E1_GENERATION_CONFIG=vllm
export E1_VLLM_VERSION
E1_VLLM_VERSION="$("$python" -c 'from importlib.metadata import version; print(version("vllm"))')"
model="${E1_MODEL_ID:-$E1_MODEL_SOURCE}"
data="${E1_DATA_DIR:-$PWD/data}"
out="${E1_OUT:-$project/experiments/e1-16k}"
logdir="$project/logs"
mkdir -p "$logdir"
log="$(mktemp "$logdir/e1-${SLURM_JOB_ID}-XXXXXX.log")"
echo "Job $SLURM_JOB_ID on $(hostname), vLLM $E1_VLLM_VERSION, server log $log"
echo "Output directory $out"
cost_options=()
if [[ -n "${E1_COST_MODEL:-}" ]]; then cost_options+=(--cost-model "$E1_COST_MODEL"); fi
if [[ -n "${E1_INPUT_COEFFICIENT:-}" || -n "${E1_OUTPUT_COEFFICIENT:-}" ]]; then
    cost_options+=(--cost-coefficients "${E1_INPUT_COEFFICIENT:?Set both cost coefficients}"
                   "${E1_OUTPUT_COEFFICIENT:?Set both cost coefficients}")
fi
"$python" -m e1 --check --data "$data" --model "$model" "${cost_options[@]}"

# The server and runner are children of this single GPU batch step.
port="${E1_PORT:-$("$python" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')}"
url="http://127.0.0.1:$port/v1"
export VLLM_API_KEY E1_API_KEY
VLLM_API_KEY="$("$python" -c 'import secrets; print(secrets.token_hex(24))')"
E1_API_KEY="$VLLM_API_KEY"
server_args=(serve "$E1_MODEL_SOURCE" --served-model-name "$model" --host 127.0.0.1 --port "$port"
             --dtype "$E1_DTYPE" --max-model-len "$E1_MAX_MODEL_LEN" --generation-config "$E1_GENERATION_CONFIG")
if [[ -n "${E1_REVISION:-}" ]]; then server_args+=(--revision "$E1_REVISION"); fi
server_pid=""
runner_pid=""
cleanup() {
    trap - EXIT INT TERM
    for pid in "$runner_pid" "$server_pid"; do
        if [[ -n "$pid" ]]; then
            kill -TERM "$pid" 2>/dev/null || true
            wait "$pid" 2>/dev/null || true
        fi
    done
}
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
"$vllm" "${server_args[@]}" >"$log" 2>&1 &
server_pid=$!
deadline=$((SECONDS + ${E1_STARTUP_SECONDS:-1200}))
while true; do
    if ! kill -0 "$server_pid" 2>/dev/null || (( SECONDS >= deadline )); then
        echo "vLLM failed to become ready. Check $log" >&2
        exit 1
    fi
    if "$python" - "$url/models" "$model" <<'PY'
import json, os, sys, urllib.request
try:
    req = urllib.request.Request(sys.argv[1], headers={"Authorization": "Bearer " + os.environ["E1_API_KEY"]})
    with urllib.request.urlopen(req, timeout=5) as response:
        ids = [m["id"] for m in json.load(response)["data"]]
    sys.exit(0 if sys.argv[2] in ids else 1)
except (OSError, KeyError, ValueError):
    sys.exit(1)
PY
    then break; fi
    sleep 5
done

options=("${cost_options[@]}")
if [[ "${E1_DISABLE_THINKING:-1}" == 1 ]]; then options+=(--disable-thinking); fi
"$python" -u -m e1 --data "$data" --out "$out" --endpoint "$url/chat/completions" \
    --model "$model" --seeds 101 202 303 --temperature 0.7 --top-p 1.0 "${options[@]}" &
runner_pid=$!
wait "$runner_pid"
runner_pid=""
