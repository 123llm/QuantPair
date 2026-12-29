#!/bin/bash
# What the gradient-free arm costs on an A100, and how often its objective is
# degenerate.
#
# The workstation measured 2.8 s per query for the activation-quantised build, but
# the 4080 was at 16.0 of its 16.4 GB while doing it, so that number is a ceiling
# set by memory pressure rather than the arm's real cost. The arm runs on the
# A100, so it is measured there.
#
# Both builds are timed: the released build says what a plain forward pass costs
# here, and the difference is the fake-quantiser's overhead.
#
#   sbatch -p a100x --gpus=1 --time=00:30:00 -o logs/smoke_square_%j.out \
#     code/scripts/px/smoke_square.sh
set -u
source "$HOME/HDD_POOL/quantpair/code/scripts/px/env.sh"
PY="$QUANTPAIR_PYTHON"
OUT=results/raw/px_smoke
mkdir -p "$OUT" results/logs logs

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

for B in released w8a8; do
  echo
  echo "=== $B, 40 queries on 4 images ==="
  EXTRA=""
  [ "$B" = "w8a8" ] && EXTRA="--act_mode dynamic"
  "$PY" code/attacks/square.py --model "$QUANTPAIR_MODEL_A" \
    --manifest data/nips17/manifest_probe.jsonl \
    --out_dir "$OUT/square_${B}_q40" --build "$B" --component both $EXTRA \
    --objective untargeted --eps 4 --queries 40 --limit 4 \
    --tag "px-square-$B" 2>&1 | grep -v "Loading weights" | tail -8
done

echo
echo "=== how often is the untargeted objective degenerate on this build? ==="
# one forward per item, so cheap: the fraction decides whether the arm can say
# anything at all, and it is the same question decisions.md item 38 answered for
# the gradient arm on 40 items.
"$PY" code/attacks/square.py --model "$QUANTPAIR_MODEL_A" \
  --manifest data/nips17/manifest_probe.jsonl \
  --out_dir "$OUT/square_degen_probe" --build w8a8 --component both \
  --act_mode dynamic --objective untargeted --eps 4 --queries 2 --limit 100 \
  --tag px-square-degen 2>&1 | grep -v "Loading weights" | tail -6
echo "SMOKE_SQUARE_DONE"
