#!/usr/bin/env bash
# Submit from the checkout. An optional first argument names a completed E5 cache.
set -euo pipefail
umask 077
cd "${BASE_CODE_DIR:-$PWD}"
project="${BASE_PROJECT_DIR:-$(dirname "$PWD")}"
dependency=()
case $# in
    0)
        # Do not pass an E2 output or strong model override to the cache job.
        job="$(unset BASE_OUT BASE_ROOT_PATH; sbatch --parsable slurm/e5.slurm cheap-cache)"
        job="${job%%;*}"
        [[ "$job" =~ ^[0-9]+$ ]] || { echo "Unexpected cache job ID" >&2; exit 1; }
        dependency=("--dependency=afterok:$job" --kill-on-invalid-dep=yes)
        cache="$project/experiments/e5-cheap-cache-$job"
        echo "Shared 4B cache job $job, output $cache"
        ;;
    1)
        cache="$1"
        [[ -f "$cache/cache.json" && -f "$cache/shared.jsonl" ]] ||
            { echo "Expected a completed E5 cheap-cache directory" >&2; exit 2; }
        ;;
    *) echo "Usage: bash slurm/submit-e2.sh [E5_CACHE_DIR]" >&2; exit 2 ;;
esac
exec sbatch "${dependency[@]}" slurm/e2.slurm --cache "$cache"
