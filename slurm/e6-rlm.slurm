#!/usr/bin/env bash
#SBATCH --job-name=oolong-e6-rlm
#SBATCH --account=mansours
#SBATCH --partition=gpu
#SBATCH --gpus-per-node=nvidia_h100_nvl:2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=192G
#SBATCH --time=12:00:00
#SBATCH --no-requeue
#SBATCH --signal=B:TERM@90
#SBATCH --output=slurm-e6-rlm-%j.out

set -euo pipefail
umask 077
: "${SLURM_JOB_ID:?Use sbatch}" "${SLURMD_NODENAME:?Compute node required}"
cd "${BASE_CODE_DIR:-$SLURM_SUBMIT_DIR}"
module=e6
variant=rlm
source slurm/baselines.sh
