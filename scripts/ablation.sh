#!/usr/bin/env bash
# Offline allocation-policy ablation. CPU only: cached observations, no model calls,
# no GPU and no Slurm allocation. Every arm shares one graph, one operation set,
# one budget and one cache, so only the route generator varies.
set -euo pipefail

PY="${PY:-../.venv-e3/bin/python}"
ROOT="${ROOT:-.}"
WINDOW="${WINDOW:-8192}"
OUT="${OUT:-../experiments/ablation-$(date +%Y%m%d-%H%M%S)}"
SEEDS="${SEEDS:-0 1 2 3 4 5 6 7 8 9}"
# The six pairs IDs are the frozen E6/E7 panel. count and mode are the second
# and third answer structures, included to separate mechanism from benchmark.
TASKS="${TASKS:-pairs:1 pairs:4 pairs:8 pairs:10 pairs:11 pairs:20 count:HUM mode}"
POLICIES="${POLICIES:-adaptive static random confidence}"
LEVELS="${LEVELS:-I0 I1 I2}"
BUDGETS="${BUDGETS:-5 10 19 40 78}"

export PYTHONPATH="${PYTHONPATH:-.}"

if [ ! -d "$ROOT/labels" ]; then
    echo "No $ROOT/labels directory. Set ROOT to the folder holding data/ and labels/." >&2
    exit 1
fi

mkdir -p "$OUT/contracts"
echo "Writing to $OUT"

for level in $LEVELS; do
    for budget in $BUDGETS; do
        # fallback=true spends the whole budget; fallback=false stops when no
        # positive-impact item remains, which is where a cost saving would appear.
        for fallback in true false; do
            tag="${level}-v${budget}-fb${fallback}"
            contract="$OUT/contracts/$tag.json"
            cat > "$contract" <<EOF
{"verifications": $budget, "batch": 2, "classify_batch": 64, "level": "$level", "fallback": $fallback}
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
