#!/bin/bash
# Second smoke test on this cluster, for the dense NF4 path.
#
# The first smoke (smoke.sh) ran before the NF4 builds were changed to replace
# every bitsandbytes 4-bit module with a dense Linear holding its dequantized
# weight. The formal run uses that path for every NF4 cell, so it is checked here
# the same way it was checked on the workstation: the dense replica must agree
# with the native 4-bit modules item by item, and a gradient attack must run
# through it.
#
#   sbatch -p a100x --gpus=1 --time=00:30:00 -o logs/smoke_dense_%j.out \
#     code/scripts/px/smoke_dense.sh
set -u
source "$HOME/HDD_POOL/quantpair/code/scripts/px/env.sh"
PY="$QUANTPAIR_PYTHON"
OUT=results/raw/px_smoke
mkdir -p "$OUT" results/logs logs

echo "=== card ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

echo
echo "=== 1. which path the loader takes ==="
"$PY" - <<'PYEOF'
import os, sys
sys.path.insert(0, os.path.join(os.environ["QUANTPAIR_ROOT"], "code", "builds"))
import registry as R
print("densify available:", hasattr(R, "densify"))
print("BuildSpec has native:", "native" in R.BuildSpec.__dataclass_fields__)
PYEOF

echo
echo "=== 2. the dense replica, 20 items ==="
"$PY" code/eval/run_version.py --model "$QUANTPAIR_MODEL_A" \
  --kind nf4 --variant vis --tag px-dense-nf4vis \
  --manifest data/nips17/manifest_probe.jsonl \
  --out "$OUT/dense_nf4vis.jsonl" --limit 20 2>&1 | tail -4

echo
echo "=== 3. the native 4-bit modules, the same 20 items ==="
"$PY" code/eval/run_version.py --model "$QUANTPAIR_MODEL_A" \
  --kind nf4 --variant vis --native --tag px-native-nf4vis \
  --manifest data/nips17/manifest_probe.jsonl \
  --out "$OUT/native_nf4vis.jsonl" --limit 20 2>&1 | tail -4

echo
echo "=== 4. do they agree? (gate 1, repeated on this machine) ==="
"$PY" code/scripts/px/compare_machines.py \
  --a "$OUT/native_nf4vis.jsonl" --b "$OUT/dense_nf4vis.jsonl"

echo
echo "=== 5. a gradient attack through the dense replica, 4 images ==="
"$PY" code/attacks/attack.py --model "$QUANTPAIR_MODEL_A" \
  --manifest data/nips17/manifest_probe.jsonl \
  --out_dir "$OUT/dense_attack20" --build nf4 --component vis \
  --objective targeted --eps 4 --steps 20 --limit 4 --tag px-dense-smoke 2>&1 | tail -5
echo "SMOKE_DENSE_DONE"
