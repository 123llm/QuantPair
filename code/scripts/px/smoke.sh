#!/bin/bash
# The smoke test this cluster's use is conditional on: before any formal cell
# runs here, check that this machine reproduces the workstation's records and
# measure what a cell actually costs on an A100.
#
#   sbatch -p a100x --gpus=1 --time=00:40:00 -o logs/%j.out code/scripts/px/smoke.sh
set -u
# Slurm copies the submitted script to a scratch path, so $0 says nothing about
# where the project is; the project root is fixed on this account.
source "$HOME/HDD_POOL/quantpair/code/scripts/px/env.sh"
PY="$QUANTPAIR_PYTHON"
mkdir -p results/raw/px_smoke results/logs

echo "=== card ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
"$PY" -c "import torch, transformers, bitsandbytes as bnb; \
  print('torch', torch.__version__, '| transformers', transformers.__version__, \
        '| bitsandbytes', bnb.__version__)"

echo
echo "=== 1. the released build on clean images, to compare with the 4080 ==="
"$PY" code/eval/run_version.py --model "$QUANTPAIR_MODEL_A" \
  --kind released --tag px-released-clean \
  --manifest data/nips17/manifest_probe.jsonl \
  --out results/raw/px_smoke/released_clean.jsonl --limit 40 2>&1 | tail -3

echo
echo "=== 2. agreement with the workstation, item by item ==="
"$PY" code/scripts/px/compare_machines.py \
  --a results/raw/px_smoke/ref_4080_clean.jsonl \
  --b results/raw/px_smoke/released_clean.jsonl

echo
echo "=== 3. per-tensor check of the three component builds ==="
for V in both lm vis; do
  "$PY" code/builds/per_tensor_check.py --model "$QUANTPAIR_MODEL_A" --variant $V 2>&1 \
    | grep -E "PASS|FAIL|quantis|identical" | head -4 | sed "s/^/  $V  /"
done

echo
echo "=== 4. what a cell costs here: 20 steps on 8 images ==="
"$PY" code/attacks/attack.py --model "$QUANTPAIR_MODEL_A" \
  --manifest data/nips17/manifest_probe.jsonl \
  --out_dir results/raw/px_smoke/attack20 --build released --objective targeted \
  --eps 4 --steps 20 --limit 8 --tag px-smoke 2>&1 | tail -4
echo "SMOKE_DONE"
