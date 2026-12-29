#!/usr/bin/env bash
# The dose ladder again, on the support a weight-only quantizer has.
#
# The first ladder (revision_runs.sh) selected the image pathway's weights by
# shape, which also takes the position-embedding table: a tensor NF4 leaves
# bit-identical and that holds 0.86 of the selection's squared norm. Its doses
# therefore disturbed a tensor no deployment build disturbs, and NF4's own rho read
# 0.036 on that axis against 0.095 over the 104 layers it changes. This ladder
# doses those 104 nn.Linear weights and nothing else, so noise, simulated rounding
# and NF4 share one axis; two position-table-only doses say what the table itself
# contributes.
set -u
cd /opt/quantpair
exec 9>/tmp/quantpair_gpu.lock
flock 9
PY=.venv/bin/python
MODEL=models/Qwen__Qwen3-VL-2B-Instruct
SRC=results/raw/attack/main/B-released-targeted-eps4-s0
LOG=results/logs
OUT=results/raw/eval/rev2
mkdir -p "$LOG" "$OUT"

dose () {   # name scope mode level
  local name=$1 scope=$2 mode=$3 level=$4
  for which in adv clean; do
    local want=600; [ "$which" = clean ] && want=200
    local out="$OUT/B-released-targeted-eps4-s0--on-$name-$which.jsonl"
    if [ -s "$out" ] && [ "$(wc -l < "$out")" -ge "$want" ]; then echo "skip $name $which"; continue; fi
    echo "=== $name $which $(date +%H:%M:%S)"
    $PY code/eval/run_version.py --model "$MODEL" --kind visdose --dose_scope "$scope" \
        --dose_mode "$mode" --dose_level "$level" --seed 0 --tag "$name" \
        --manifest "$SRC/manifest_$which.jsonl" --out "$out" --limit "$want" \
        > "$LOG/rev2_$name.$which.log" 2>&1 || echo "FAILED $name $which"
  done
}
for b in 8 6 5 4 3; do dose "linrtn$b" vislinear rtn "$b"; done
for lv in 0.01 0.025 0.05 0.095 0.15 0.25; do dose "linnoise${lv#0.}" vislinear noise "$lv"; done
for lv in 0.036 0.095; do dose "posnoise${lv#0.}" posembed noise "$lv"; done
echo "ladder done $(date +%H:%M:%S)"
