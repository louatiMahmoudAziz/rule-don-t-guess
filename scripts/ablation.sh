#!/usr/bin/env bash
# Offline allocation-policy ablation. CPU only: cached observations, no model calls,
# no GPU and no Slurm allocation. Every arm shares one graph, one operation set,
# one budget and one cache, so only the route generator varies.
#
# The budget sweep runs to 100%, where every policy converges on the strong pass.
# A dip before that point, or a gated arm above the ceiling, is the result that
# decides the paper, so do not stop the curve early.
set -euo pipefail

PY="${PY:-../.venv-e3/bin/python}"
ROOT="${ROOT:-.}"
WINDOW="${WINDOW:-32768}"
OUT="${OUT:-../experiments/ablation-$(date +%Y%m%d-%H%M%S)}"
SEEDS="${SEEDS:-101 202 303}"
POLICIES="${POLICIES:-adaptive static random confidence}"
LEVELS="${LEVELS:-I1 I2}"
BUDGET_PCT="${BUDGET_PCT:-0 2.5 5 10 20 50 100}"
BATCH="${BATCH:-2}"
CLASSIFY_BATCH="${CLASSIFY_BATCH:-64}"

# All 20 official queries, plus the count and mode answer structures. Scoring the
# full set alongside the six-query panel is free on cached labels.
if [ -z "${TASKS:-}" ]; then
    TASKS=""
    for q in $(seq 1 20); do TASKS="$TASKS pairs:$q"; done
    TASKS="$TASKS count:HUM mode"
fi

case "$WINDOW" in
    1024) N=14 ;; 2048) N=39 ;; 4096) N=89 ;; 8192) N=188 ;;
    16384) N=388 ;; 32768) N=787 ;; 65536) N=1585 ;; 131072) N=3182 ;;
    *) echo "Set RECORDS for window $WINDOW" >&2; N="${RECORDS:?}" ;;
esac
export PYTHONPATH="${PYTHONPATH:-.}"

if [ ! -d "$ROOT/labels" ]; then
    echo "No $ROOT/labels directory. Set ROOT to the folder holding data/ and labels/." >&2
    exit 1
fi

mkdir -p "$OUT/contracts"
echo "Writing to $OUT  (window $WINDOW, $N records)"

for level in $LEVELS; do
    for pct in $BUDGET_PCT; do
        budget=$(awk -v n="$N" -v p="$pct" 'BEGIN{printf "%d", int(n*p/100)}')
        # fallback=true spends the whole budget; fallback=false stops when no
        # positive-impact item remains, which is where a cost saving would appear.
        for fallback in true false; do
            tag="${level}-p${pct}-v${budget}-fb${fallback}"
            contract="$OUT/contracts/$tag.json"
            cat > "$contract" <<EOF
{"verifications": $budget, "batch": $BATCH, "classify_batch": $CLASSIFY_BATCH,
 "level": "$level", "fallback": $fallback}
EOF
            if [ -f "$OUT/$tag.jsonl" ]; then
                echo "skip $tag"
                continue
            fi
            echo "=== $tag ==="
            "$PY" scripts/compare_rdg.py "$ROOT" \
                --window "$WINDOW" \
                --contract "$contract" \
                --tasks $TASKS \
                --seeds $SEEDS \
                --policies $POLICIES \
                --out "$OUT/$tag.jsonl"
        done
    done
done

echo
echo "Complete. Summarise with:"
echo "  $PY scripts/ablation_report.py $OUT --csv $OUT/summary.csv"
