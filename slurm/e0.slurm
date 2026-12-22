#!/usr/bin/env bash
#SBATCH --job-name=e0-calibration
#SBATCH --account=mansours
#SBATCH --partition=gpu
#SBATCH --gpus-per-node=nvidia_h100_nvl:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --no-requeue
#SBATCH --output=slurm-e0-%j.out

set -euo pipefail
umask 077
: "${SLURM_JOB_ID:?Submit with sbatch from the checkout root}"
: "${SLURMD_NODENAME:?E0 requires a Slurm compute node}"
cd "${E0_CODE_DIR:-$SLURM_SUBMIT_DIR}"
[[ -f e0/__main__.py ]] || { echo "Submit from the checkout root" >&2; exit 2; }
project="${E0_PROJECT_DIR:-$(dirname "$PWD")}"
venv="${E0_VENV:-$project/.venv}"
models="${E0_MODELS_DIR:-$project/models}"
out="${E0_OUT:-$project/experiments/e0-$SLURM_JOB_ID}"
export PATH="$venv/bin:$PATH" HF_HOME="${HF_HOME:-$project/cache/huggingface}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 PYTHONUTF8=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python="$venv/bin/python"
[[ -x "$python" ]] || { echo "Check E0_VENV ($venv)" >&2; exit 2; }

mkdir -p "$project/logs"
log="$(mktemp "$project/logs/e0-$SLURM_JOB_ID-XXXXXX.log")"
echo "E0 job $SLURM_JOB_ID on $SLURMD_NODENAME, log $log, output $out"
exec "$python" -u -m e0 run --out "$out" --models \
    "${E0_MODEL_4B:-$models/Qwen3-4B}" \
    "${E0_MODEL_8B:-$models/Qwen3-8B}" \
    "${E0_MODEL_32B:-$models/Qwen3-32B}" >"$log" 2>&1
