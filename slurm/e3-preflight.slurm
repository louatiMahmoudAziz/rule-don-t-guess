#!/usr/bin/env bash
#SBATCH --job-name=e3-check
#SBATCH --account=mansours
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:05:00
#SBATCH --output=slurm-e3-check-%j.out

set -euo pipefail
umask 077
: "${SLURM_JOB_ID:?Use sbatch}" "${SLURMD_NODENAME:?Compute node required}"
cd "${E3_CODE_DIR:-$SLURM_SUBMIT_DIR}"
project="${E3_PROJECT_DIR:-$(dirname "$PWD")}"
exec "${E3_RUNNER_VENV:-$project/.venv-e3}/bin/python" -m e3 --probe --data "${E3_DATA_DIR:-$PWD/data}"
