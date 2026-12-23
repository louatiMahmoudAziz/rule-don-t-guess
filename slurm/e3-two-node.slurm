#!/usr/bin/env bash
#SBATCH --job-name=oolong-e3-pair
#SBATCH --account=mansours
#SBATCH --partition=short-gpu
#SBATCH --nodes=2
#SBATCH --ntasks=2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=nvidia_h100_nvl:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --no-requeue
#SBATCH --signal=TERM@90
#SBATCH --output=slurm-e3-pair-%j.out

set -euo pipefail
umask 077
: "${SLURM_JOB_ID:?Use sbatch}" "${SLURMD_NODENAME:?Compute node required}"
[[ ${SLURM_JOB_NUM_NODES:-0} == 2 && ${SLURM_JOB_PARTITION:-} == short-gpu ]] ||
    { echo "Expected two short-gpu nodes" >&2; exit 2; }
mapfile -t hosts < <(scontrol show hostnames "${SLURM_JOB_NODELIST:?Missing allocation}")
[[ ${#hosts[@]} == 2 && ${hosts[0]} != "${hosts[1]}" ]] ||
    { echo "Expected two distinct allocated nodes" >&2; exit 2; }
export E3_FIRST_NODE="${hosts[0]}" E3_SECOND_NODE="${hosts[1]}"
cd "${E3_CODE_DIR:-$SLURM_SUBMIT_DIR}"
project="${E3_PROJECT_DIR:-$(dirname "$PWD")}"
export E3_VENV="${E3_VENV:-$project/.venv}"
runner="${E3_RUNNER_VENV:-$project/.venv-e3}/bin/python"
export E3_DATA_DIR="${E3_DATA_DIR:-$PWD/data}"
export E3_ROOT_PATH="${E3_ROOT_PATH:-$project/models/Qwen3-32B}"
export E3_RECURSIVE_PATH="${E3_RECURSIVE_PATH:-$project/models/Qwen3-4B}"
export HF_HOME="${HF_HOME:-$project/cache/huggingface}" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PATH="$E3_VENV/bin:$PATH" VLLM_NO_USAGE_STATS=1 PYTHONUTF8=1
unset E3_API_KEY VLLM_API_KEY SSLKEYLOGFILE
variant=relaxed
if (( $# )) && [[ $1 != --* ]]; then variant=$1; shift; fi
case "$variant" in pilot|relaxed|paper-adapted) ;; *) echo "Unknown E3 condition" >&2; exit 2 ;; esac
export E3_OUT="${E3_OUT:-$project/experiments/e3-two-node-$variant-$SLURM_JOB_ID}"
[[ ! -e "$E3_OUT" ]] || { echo "Output exists" >&2; exit 2; }
mkdir -p "$project/logs"
export E3_PAIR_LOGS
E3_PAIR_LOGS="$(mktemp -d "$project/logs/e3-two-node-$SLURM_JOB_ID-XXXXXXXX")"
echo "E3 $variant on $E3_FIRST_NODE and $E3_SECOND_NODE, output $E3_OUT, logs $E3_PAIR_LOGS"

# One step owns both ranks. An abnormal exit terminates its peer.
exec srun --nodes=2 --ntasks=2 --ntasks-per-node=1 --distribution=block \
    --gpus-per-node=nvidia_h100_nvl:1 --cpus-per-task=8 --kill-on-bad-exit=1 \
    "$runner" -u -m e3_cluster "$variant" "$@"
