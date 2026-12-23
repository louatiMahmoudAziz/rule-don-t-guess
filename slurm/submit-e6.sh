#!/usr/bin/env bash
# Submit the six standard E6 conditions. An existing E6 cheap-only run replaces the first job.
set -euo pipefail
umask 077
cd "${BASE_CODE_DIR:-$PWD}"
project="${BASE_PROJECT_DIR:-$(dirname "$PWD")}"
if [[ -n "${BASE_OUT:-}" || -n "${BASE_ROOT_PATH:-}" || "${BASE_CONTEXT_LIMIT:-32768}" != 32768 ]]; then
    echo "Unset BASE_OUT, BASE_ROOT_PATH and any nonstandard BASE_CONTEXT_LIMIT for the six-job suite." >&2
    exit 2
fi
echo "E6 CodeAct alone uses the 40960-token server window."
dependency=()
case $# in
    0)
        job="$(sbatch --parsable slurm/e6.slurm cheap-only)"
        job="${job%%;*}"
        [[ "$job" =~ ^[0-9]+$ ]] || { echo "Unexpected cache job ID" >&2; exit 1; }
        dependency=("--dependency=afterok:$job" --kill-on-invalid-dep=yes)
        cache="$project/experiments/e6-cheap-only-$job"
        echo "E6 cheap-only job $job, output $cache"
        ;;
    1)
        cache="$1"
        [[ -f "$cache/cache.json" && -f "$cache/shared.jsonl" ]] ||
            { echo "Expected an E6 cheap-only directory" >&2; exit 2; }
        ;;
    *) echo "Usage: bash slurm/submit-e6.sh [E6_CHEAP_ONLY_DIR]" >&2; exit 2 ;;
esac
for variant in ours-10 ours-full; do
    sbatch "${dependency[@]}" slurm/e6.slurm "$variant" --cache "$cache"
done
sbatch slurm/e6.slurm strong-only
sbatch slurm/e6.slurm codeact
sbatch slurm/e6-rlm.slurm
