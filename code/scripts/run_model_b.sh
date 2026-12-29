#!/bin/bash
# Model B's whole matrix on the workstation's 4080.
#
# The researcher moved model B here from the 5080 laptop on 2026-12-09
# (docs/decisions.md 46). Nothing of model B had run anywhere, so the unit is
# intact on one card, as protocol 1 requires.
#
# Two shards, not three. Measured peaks on this card: 4.60 GiB for a bf16 gradient
# attack, 4.82 GiB for the NF4 dense replica, and 8.85 GiB for the single-precision
# attack cell that only model B has. There is one such cell, so at most one shard
# runs it at a time and the worst case is 8.85 + 4.82 = 13.7 GiB against the
# roughly 15.0 GiB a process can have here. Three shards would be 14.5 GiB of bf16
# alone, which is the regime where this card was measured running 26 times slower
# today -- not worth the wall clock it would save.
#
# Cells that are already complete are skipped, so this can be stopped and restarted.
set -u
cd /opt/quantpair
export QUANTPAIR_ROOT=/opt/quantpair
export QUANTPAIR_PYTHON=/opt/quantpair/.venv/bin/python
export QUANTPAIR_MODEL_B=/opt/quantpair/models/Qwen__Qwen3-VL-2B-Instruct
export QUANTPAIR_GPU_B=4080
export QUANTPAIR_SURROGATE_DIR=/opt/quantpair/models
# measured on this card: 2.9 s/image at 20 steps for the released build, so about
# 29 s at the protocol's 200 steps (code/scripts/b_check.sh)
export QUANTPAIR_SEC_ATTACK_B=29.0
export QUANTPAIR_SEC_EVAL=1.2
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
N=${1:-2}
mkdir -p results/logs

nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
"$QUANTPAIR_PYTHON" code/scripts/run_matrix.py --model B --split main --plan \
  2>&1 | head -10

pids=()
for ((S = 0; S < N; S++)); do
  "$QUANTPAIR_PYTHON" code/scripts/run_matrix.py --model B --run --split main \
      --shard "$S" --nshards "$N" \
      > "results/logs/b_shard_${S}_of_${N}.log" 2>&1 &
  pids+=($!)
  sleep 25                     # stagger the model loads so they do not collide
done
echo "started ${#pids[@]} shards: $(date -Is)"

fail=0
for p in "${pids[@]}"; do
  wait "$p" || fail=$((fail + 1))
done
echo "shards finished, $fail of ${#pids[@]} returned non-zero: $(date -Is)"
"$QUANTPAIR_PYTHON" code/scripts/run_matrix.py --model B --split main --plan \
  2>&1 | head -10
echo MODEL_B_DONE
