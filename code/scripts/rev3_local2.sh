#!/usr/bin/env bash
# Third review round, unit A3 on the RTX 4080: where the simulated W8A8 build's
# transfer gap comes from. Its weight rounding changes the vision linear weights
# by rho_V = 0.011 (results/rev3/rho_w8a8_A.json), where 8-bit weight rounding
# costs nothing measurable, yet the formal run measured a gap of 0.068.
#
# Evaluation only: model A's formal perturbations (600 images, the files the
# formal run evaluated, copied from the supercomputer with their hashes checked)
# are evaluated here on the released build and on four W8A8 variants, so the
# reference arm and every variant are on this card.
set -u
cd /opt/quantpair
exec 9>/tmp/quantpair_gpu.lock
flock 9
PY=.venv/bin/python
LOG=results/logs
EV=results/raw/eval/rev3
MAN=results/raw/runtime600/manifest_adv.jsonl
MA=/opt/quantpair/models/Qwen__Qwen3-VL-4B-Instruct
mkdir -p $EV
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

ev () {   # tag "build args"
  local out="$EV/A3-formal--on-$1-adv.jsonl"
  [ -s "$out" ] && return 0
  echo "    eval A3 on $1 $(date +%H:%M:%S)"
  $PY code/eval/run_version.py --model $MA $2 --tag "$1" --manifest $MAN --out "$out.part" \
      > "$LOG/rev3_A3.$1.log" 2>&1 && mv "$out.part" "$out" || echo "FAILED eval A3 $1"
}

ev released     "--kind released --variant none"
ev w8a8         "--kind w8a8 --variant both --act_mode dynamic"
ev w8a8vis      "--kind w8a8 --variant vis --act_mode dynamic"
ev w8a8lm       "--kind w8a8 --variant lm --act_mode dynamic"
ev w8only       "--kind w8a8 --variant both --act_mode none"
echo "A3 done $(date +%H:%M:%S)"
