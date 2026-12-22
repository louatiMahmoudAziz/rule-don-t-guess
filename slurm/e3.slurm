#!/usr/bin/env bash
#SBATCH --job-name=oolong-e3
#SBATCH --account=mansours
#SBATCH --partition=gpu
#SBATCH --gpus-per-node=nvidia_h100_nvl:2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=192G
#SBATCH --time=06:00:00
#SBATCH --no-requeue
#SBATCH --signal=B:TERM@90
#SBATCH --output=slurm-e3-%j.out

set -euo pipefail
umask 077
: "${SLURM_JOB_ID:?Use sbatch}" "${SLURMD_NODENAME:?Compute node required}"
cd "${E3_CODE_DIR:-$SLURM_SUBMIT_DIR}"
project="${E3_PROJECT_DIR:-$(dirname "$PWD")}"
venv="${E3_VENV:-$project/.venv}"
runner="${E3_RUNNER_VENV:-$project/.venv-e3}/bin/python"
data="${E3_DATA_DIR:-$PWD/data}"
variant="${1:-relaxed}"
if (( $# )); then shift; fi
case "$variant" in pilot|relaxed|paper-adapted) ;; *) echo "Unknown E3 condition" >&2; exit 2 ;; esac
root="${E3_ROOT_MODEL:-Qwen3-32B}"
leaf="${E3_RECURSIVE_MODEL:-Qwen3-4B}"
export E3_ROOT_PATH="${E3_ROOT_PATH:-$project/models/$root}"
export E3_RECURSIVE_PATH="${E3_RECURSIVE_PATH:-$project/models/$leaf}"
out="${E3_OUT:-$project/experiments/e3-$variant-$SLURM_JOB_ID}"
context="${E3_CONTEXT_LIMIT:-32768}"
export HF_HOME="${HF_HOME:-$project/cache/huggingface}" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PATH="$venv/bin:$PATH" VLLM_NO_USAGE_STATS=1 PYTHONUTF8=1

IFS=, read -r -a devices <<< "${CUDA_VISIBLE_DEVICES:?Two Slurm GPUs required}"
[[ ${#devices[@]} == 2 && ${devices[0]} != "${devices[1]}" ]] || { echo "Expected two distinct GPUs" >&2; exit 2; }
[[ ! -e "$out" && -f "$E3_ROOT_PATH/config.json" && -f "$E3_RECURSIVE_PATH/config.json" ]] ||
    { echo "Check output and both local model directories" >&2; exit 2; }
export E3_VLLM_VERSION
E3_VLLM_VERSION="$("$venv/bin/python" -c 'from importlib.metadata import version; print(version("vllm"))')"
[[ "$E3_VLLM_VERSION" == 0.24.0 ]] || { echo "Expected vLLM 0.24.0" >&2; exit 2; }

ports="$("$runner" - <<'PY'
import socket
sockets=[socket.socket(),socket.socket()]
for s in sockets:
    s.bind(("127.0.0.1",0))
print(*(s.getsockname()[1] for s in sockets))
PY
)"
read -r root_port leaf_port <<< "$ports"
options=("$@" --data "$data" --variant "$variant" --root "$root" --recursive "$leaf"
         --root-port "$root_port" --recursive-port "$leaf_port" --context-limit "$context" --out "$out")
"$runner" -m e3 --probe "${options[@]}"
mkdir -p "$project/logs"
logs="$(mktemp -d "$project/logs/e3-$SLURM_JOB_ID-XXXXXX")"
echo "E3 $variant, output $out, logs $logs"
export E3_API_KEY VLLM_API_KEY
E3_API_KEY="$("$runner" -c 'import secrets; print(secrets.token_hex(24))')"
VLLM_API_KEY="$E3_API_KEY"
pids=()
cleanup() {
    trap - EXIT INT TERM
    for pid in "${pids[@]}"; do kill -TERM "$pid" 2>/dev/null || true; done
    for pid in "${pids[@]}"; do wait "$pid" 2>/dev/null || true; done
}
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
start_server() {
    CUDA_VISIBLE_DEVICES="$1" "$venv/bin/vllm" serve "$2" --served-model-name "$3" \
        --host 127.0.0.1 --port "$4" --dtype bfloat16 --max-model-len "$context" \
        --generation-config vllm --max-num-seqs 1 >"$logs/$5.log" 2>&1 &
    pids+=("$!")
}
start_server "${devices[0]}" "$E3_ROOT_PATH" "$root" "$root_port" root
start_server "${devices[1]}" "$E3_RECURSIVE_PATH" "$leaf" "$leaf_port" recursive
deadline=$((SECONDS+${E3_STARTUP_SECONDS:-1200}))
until "$runner" - "$root_port" "$root" "$leaf_port" "$leaf" <<'PY'
import sys, urllib.request, os, json
for port,model in zip(sys.argv[1::2],sys.argv[2::2]):
    request=urllib.request.Request("http://127.0.0.1:"+port+"/v1/models",
                                   headers={"Authorization":"Bearer "+os.environ["E3_API_KEY"]})
    try:
        with urllib.request.urlopen(request,timeout=5) as r:
            if model not in [m["id"] for m in json.load(r)["data"]]:
                sys.exit(1)
    except (OSError,KeyError,ValueError):
        sys.exit(1)
PY
do
    kill -0 "${pids[0]}" && kill -0 "${pids[1]}" && (( SECONDS < deadline )) ||
        { echo "Server startup failed. Inspect $logs" >&2; exit 1; }
    sleep 5
done
"$runner" -u -m e3 "${options[@]}" &
pids+=("$!")
wait "${pids[2]}"
