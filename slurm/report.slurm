#!/usr/bin/env bash
#SBATCH --job-name=oolong-report
#SBATCH --account=mansours
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=slurm-report-%j.out

set -euo pipefail
umask 077
: "${SLURM_JOB_ID:?Use sbatch}" "${SLURMD_NODENAME:?Compute node required}"
cd "${BASE_CODE_DIR:-$SLURM_SUBMIT_DIR}"
project="${BASE_PROJECT_DIR:-$(dirname "$PWD")}"
exec "${BASE_RUNNER_VENV:-$project/.venv-e3}/bin/python" -m reporting "$@" \
    --data "${BASE_DATA_DIR:-$PWD/data}" --out "${BASE_OUT:-$project/experiments/report-$SLURM_JOB_ID}"
