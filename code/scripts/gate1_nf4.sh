#!/bin/bash
# Gate 1 for the NF4 family: the dense replica against the path a runtime runs.
#
# Protocol 7, gate 1 asks whether the dense replica every build is compared on
# answers like the packed path a deployment runtime executes. It had been checked
# for AWQ and GPTQ only, because the NF4 builds were themselves running the packed
# path and there was nothing to compare them with. Now there is: load_build
# replaces the 4-bit modules with dense Linear layers holding exactly what those
# modules would have produced.
#
#   bash code/scripts/gate1_nf4.sh [limit]
set -u
D=${QUANTPAIR_ROOT:-/opt/quantpair}
PY=${QUANTPAIR_PYTHON:-$D/.venv/bin/python}
M=${QUANTPAIR_MODEL_A:-/opt/quantpair/models/Qwen__Qwen3-VL-4B-Instruct}
LIMIT=${1:-300}
cd "$D" || exit 1
OUT=results/raw/gate1_nf4
mkdir -p "$OUT" results/builds

for V in both lm vis; do
  echo "=== nf4$V ==="
  for MODE in dense native; do
    EXTRA=""; [ "$MODE" = native ] && EXTRA="--native"
    "$PY" code/eval/run_version.py --model "$M" --kind nf4 --variant "$V" $EXTRA \
      --tag "nf4${V}-${MODE}" --manifest data/nips17/manifest_probe.jsonl \
      --out "$OUT/nf4${V}_${MODE}.jsonl" --limit "$LIMIT" \
      > "results/logs/gate1_nf4${V}_${MODE}.log" 2>&1
    grep -o "wrote .*" "results/logs/gate1_nf4${V}_${MODE}.log" | tail -1 | sed "s/^/  $MODE: /"
  done
  "$PY" code/scripts/px/compare_machines.py \
    --a "$OUT/nf4${V}_native.jsonl" --b "$OUT/nf4${V}_dense.jsonl" \
    --json "results/builds/gate1_nf4${V}.json" \
    | tee "results/builds/gate1_nf4${V}.txt"
done
echo GATE1_NF4_DONE
