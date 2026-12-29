#!/bin/bash
# Compute the pre-experiment gates from whatever records exist, on the cluster.
#
# Gates 0 and 2 need only the transfer arm; 3 and 4 need the direct-attack arm as
# well. Running this while cells are still finishing is fine: the report says
# which gates it could not evaluate rather than guessing.
#
#   bash code/scripts/px/s11_gates.sh [readout]
set -u
source "$HOME/HDD_POOL/quantpair/code/scripts/px/env.sh"
PY="$QUANTPAIR_PYTHON"
READOUT=${1:-task_error}
RAW=results/raw/eval
[ -d "$RAW/probe" ] && RAW="$RAW/probe"      # after the per-split relocation

echo "records read from $RAW: $(ls $RAW/*.jsonl 2>/dev/null | wc -l) files"
mkdir -p results/gates
"$PY" code/stats/gate_report.py --raw "$RAW" --model A --objective targeted \
  --readout "$READOUT" --eps 4 --builds results/builds \
  --out "results/gates/s11_${READOUT}.json"
