#!/bin/bash
# How many attack processes are worth running on one A100?
#
# Billing is per card-second, so the only reason to use this cluster rather than
# the workstation is that one card can hold several of these processes at once:
# a single process is no faster here than on the RTX 4080 (3.4 s/image against
# 2.9 s/image for the same 20 steps). This measures what concurrency actually
# buys, before any formal cell is submitted.
#
#   sbatch -p a100x --gpus=1 --time=00:30:00 -o logs/%j.out code/scripts/px/concurrency.sh
set -u
source "$HOME/HDD_POOL/quantpair/code/scripts/px/env.sh"
PY="$QUANTPAIR_PYTHON"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

for N in 1 4 8; do
  rm -rf results/raw/px_conc
  S=$(date +%s)
  for ((k=0; k<N; k++)); do
    "$PY" code/attacks/attack.py --model "$QUANTPAIR_MODEL_A" \
      --manifest data/nips17/manifest_probe.jsonl \
      --out_dir "results/raw/px_conc/p$k" --build released --objective targeted \
      --eps 4 --steps 20 --limit 4 --seed "$k" --tag "conc$k" \
      > "results/logs/px_conc_${N}_$k.log" 2>&1 &
  done
  wait
  E=$(date +%s)
  MEM=$(grep -ho "peak [0-9.]* GiB" results/logs/px_conc_${N}_*.log | head -1)
  OK=$(grep -l "wrote 4 images" results/logs/px_conc_${N}_*.log 2>/dev/null | wc -l)
  awk -v n="$N" -v s="$((E-S))" -v ok="$OK" -v m="$MEM" 'BEGIN{
    imgs = ok*4;
    printf "  %d processes: %d images in %ds -> %.2f s/image overall", n, imgs, s, s/imgs;
    printf "  (%d of %d processes finished, %s each)\n", ok, n, m
  }'
done
echo CONC_DONE
