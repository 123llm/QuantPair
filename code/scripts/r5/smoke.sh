#!/bin/bash
# The smoke test this laptop's use is conditional on.
#
# The 5080 is a GPU kind of its own, so it takes whole experiment units and
# nothing is run here for the paper until this reproduces the workstation's
# records item by item. The reference was made on the 4080 with the same model and
# the same images and is NOT a paper record either: it exists only for this
# comparison (protocol 1, the cross-GPU unit).
#
#   bash code/scripts/r5/smoke.sh
set -u
source "$HOME/quantpair/code/scripts/r5/env.sh"
PY="$QUANTPAIR_PYTHON"
OUT=results/raw/r5_smoke
mkdir -p "$OUT" results/logs

echo "=== card ==="
nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv,noheader
"$PY" -c "import torch, transformers, bitsandbytes as bnb, safetensors, numpy, accelerate, sys; \
  print('python', sys.version.split()[0]); \
  print('torch', torch.__version__, '| transformers', transformers.__version__, \
        '| bitsandbytes', bnb.__version__); \
  print('safetensors', safetensors.__version__, '| numpy', numpy.__version__, \
        '| accelerate', accelerate.__version__)"

for V in released nf4vis; do
  echo
  echo "=== $V on clean images, 40 items ==="
  case $V in
    released) ARGS="--kind released --variant none" ;;
    nf4vis)   ARGS="--kind nf4 --variant vis" ;;
  esac
  "$PY" code/eval/run_version.py --model "$QUANTPAIR_MODEL_B" $ARGS \
    --tag "r5-$V-clean" --manifest data/nips17/manifest_probe.jsonl \
    --out "$OUT/${V}_clean.jsonl" --limit 40 2>&1 | tail -3
  echo
  echo "=== does it agree with the 4080, item by item? ==="
  "$PY" code/scripts/px/compare_machines.py \
    --a "$OUT/ref_4080_${V}_clean.jsonl" --b "$OUT/${V}_clean.jsonl"
done

echo
echo "=== what a cell costs here: 20 steps on 8 images ==="
"$PY" code/attacks/attack.py --model "$QUANTPAIR_MODEL_B" \
  --manifest data/nips17/manifest_probe.jsonl \
  --out_dir "$OUT/attack20" --build released --objective targeted \
  --eps 4 --steps 20 --limit 8 --tag r5-smoke 2>&1 | tail -4

echo
echo "=== the transfer arm's surrogates load here? ==="
"$PY" code/attacks/transfer_mattack.py --model "$QUANTPAIR_MODEL_B" \
  --manifest data/nips17/manifest_probe.jsonl --targets data/nips17/manifest_calib.jsonl \
  --out_dir "$OUT/mattack_smoke" --steps 30 --limit 2 --tag r5-mattack-smoke 2>&1 | tail -4
echo "R5_SMOKE_DONE"
