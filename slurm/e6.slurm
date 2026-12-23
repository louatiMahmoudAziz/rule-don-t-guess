#!/usr/bin/env bash
#SBATCH --job-name=oolong-e6
#SBATCH --account=mansours
#SBATCH --partition=gpu
#SBATCH --gpus-per-node=nvidia_h100_nvl:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --no-requeue
#SBATCH --signal=B:TERM@90
#SBATCH --output=slurm-e6-%j.out

set -euo pipefail
umask 077
: "${SLURM_JOB_ID:?Use sbatch}" "${SLURMD_NODENAME:?Compute node required}"
cd "${BASE_CODE_DIR:-$SLURM_SUBMIT_DIR}"
module=e6
variant="${1:-cheap-only}"
if (( $# )); then shift; fi
if [[ "$variant" == rlm ]]; then echo "Use sbatch slurm/e6-rlm.slurm" >&2; exit 2; fi
source slurm/baselines.sh
