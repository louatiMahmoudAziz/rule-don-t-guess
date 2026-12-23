#!/usr/bin/env bash
# Sourced by the Slurm wrappers after entering the checkout.
set -euo pipefail
: "${SLURM_JOB_ID:?Use sbatch}" "${SLURMD_NODENAME:?Compute node required}"
project="${BASE_PROJECT_DIR:-$(dirname "$PWD")}"
venv="${BASE_VENV:-$project/.venv}"
runner="${BASE_RUNNER_VENV:-$project/.venv-e3}/bin/python"
data="${BASE_DATA_DIR:-$PWD/data}"
case "$module/$variant" in
    e2/paired) ;;
    e6/cheap-only|e6/strong-only|e6/ours-10|e6/ours-full|e[67]/codeact|e[67]/rlm) ;;
    e[45]/public|e[45]/forced-qa|e[45]/pairwise|e5/direct|e5/codeact|e5/cheap-cache|e5/ours-10|e5/ours-full|e5/rlm) ;;
    *) echo "Invalid condition" >&2; exit 2 ;;
esac
root="${BASE_ROOT_MODEL:-Qwen3-32B}"
if [[ "$variant" == cheap-cache || "$variant" == cheap-only ]]; then root=Qwen3-4B; fi
leaf="${BASE_RECURSIVE_MODEL:-Qwen3-4B}"
export E3_ROOT_PATH="${BASE_ROOT_PATH:-$project/models/$root}"
unset E3_RECURSIVE_PATH
out="${BASE_OUT:-$project/experiments/$module-$variant-$SLURM_JOB_ID}"
context="${BASE_CONTEXT_LIMIT:-32768}"
if [[ "$module/$variant" == e6/codeact ]]; then context=40960; fi
export HF_HOME="${HF_HOME:-$project/cache/huggingface}" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PATH="$venv/bin:$PATH" VLLM_NO_USAGE_STATS=1 PYTHONUTF8=1
IFS=, read -r -a devices <<< "${CUDA_VISIBLE_DEVICES:?Slurm GPU required}"
if [[ "$variant" == rlm ]]; then
    [[ ${#devices[@]} == 2 && ${devices[0]} != "${devices[1]}" ]] || exit 2
    export E3_RECURSIVE_PATH="${BASE_RECURSIVE_PATH:-$project/models/$leaf}"
    [[ -f "$E3_RECURSIVE_PATH/config.json" ]] || exit 2
else
    [[ ${#devices[@]} == 1 ]] || exit 2
fi
[[ ! -e "$out" && -f "$E3_ROOT_PATH/config.json" ]] ||
    { echo "Check output and local model directory" >&2; exit 2; }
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
"$runner" -m "$module" --probe "${options[@]}"
mkdir -p "$project/logs"
logs="$(mktemp -d "$project/logs/$module-$SLURM_JOB_ID-XXXXXX")"
echo "$module $variant, output $out, logs $logs"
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
    local extra=()
    if [[ "$variant" == codeact ]]; then extra=(--enable-auto-tool-choice --tool-call-parser hermes); fi
    CUDA_VISIBLE_DEVICES="$1" "$venv/bin/vllm" serve "$2" --served-model-name "$3" \
        --host 127.0.0.1 --port "$4" --dtype bfloat16 --max-model-len "$context" \
        --generation-config vllm "${extra[@]}" --max-num-seqs 1 >"$logs/$5.log" 2>&1 &
    pids+=("$!")
}
start_server "${devices[0]}" "$E3_ROOT_PATH" "$root" "$root_port" root
ready=("$root_port" "$root")
if [[ "$variant" == rlm ]]; then
    start_server "${devices[1]}" "$E3_RECURSIVE_PATH" "$leaf" "$leaf_port" recursive
    ready+=("$leaf_port" "$leaf")
fi
deadline=$((SECONDS+${BASE_STARTUP_SECONDS:-1200}))
until "$runner" - "${ready[@]}" <<'PY'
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
    for pid in "${pids[@]}"; do kill -0 "$pid" || exit 1; done
    (( SECONDS < deadline )) ||
        { echo "Server startup failed. Inspect $logs" >&2; exit 1; }
    sleep 5
done
"$runner" -u -m "$module" "${options[@]}" &
pids+=("$!")
wait "$!"
