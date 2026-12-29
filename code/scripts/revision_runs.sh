#!/usr/bin/env bash
# Revision runs, model B on the RTX 4080 -- the card every model B record was
# produced on, so the standing rule that one model's records share one kind of
# GPU still holds.
#
#   part 1  dose-response: the released-weight perturbation set of
#           B-released-targeted-eps4-s0 evaluated on builds whose vision tower is
#           disturbed by a measured amount, either by a simulated k-bit quantizer
#           or by norm-matched noise. Clean images are evaluated on each build too,
#           because a dose that breaks the model would lower the success rate for
#           a reason that has nothing to do with transfer.
#   part 2  an adversary who expects the image pathway to be disturbed: the same
#           attack averaged over the released weights and one noisy-vision copy,
#           then carried to the deployment builds.
set -u
cd /opt/quantpair
# one GPU run at a time: this script is started both on its own and from
# revision_all.sh, and two copies would attack the same cell twice
exec 9>/tmp/quantpair_gpu.lock
flock 9
PY=.venv/bin/python
MODEL=models/Qwen__Qwen3-VL-2B-Instruct
SRC=results/raw/attack/main/B-released-targeted-eps4-s0
OUT=results/raw/eval/dose
LOG=results/logs
mkdir -p "$OUT" "$LOG"

run_dose () {   # name mode level
  local name=$1 mode=$2 level=$3
  for which in adv clean; do
    local lim=0
    [ "$which" = clean ] && lim=200
    local out="$OUT/B-released-targeted-eps4-s0--on-$name-$which.jsonl"
    local want=600
    [ "$which" = clean ] && want=200
    if [ -s "$out" ] && [ "$(wc -l < "$out")" -ge "$want" ]; then
      echo "skip $name $which (done)"; continue
    fi
    echo "=== $name $which $(date +%H:%M:%S)"
    $PY code/eval/run_version.py --model "$MODEL" --kind visdose \
        --dose_mode "$mode" --dose_level "$level" --seed 0 --tag "$name" \
        --manifest "$SRC/manifest_$which.jsonl" --out "$out" --limit "$lim" \
        >> "$LOG/dose_$name.$which.log" 2>&1 || echo "FAILED $name $which"
  done
}

run_dose rtn8    rtn   8
run_dose rtn6    rtn   6
run_dose rtn5    rtn   5
run_dose rtn4    rtn   4
run_dose rtn3    rtn   3
run_dose noise01 noise 0.01
run_dose noise036 noise 0.036
run_dose noise07 noise 0.07
run_dose noise15 noise 0.15
run_dose noise30 noise 0.30
echo "part 1 done $(date +%H:%M:%S)"

# ---------------------------------------------------------------- part 2
ETAG=B-ens2-targeted-eps4-s0
EDIR=results/raw/attack/main/$ETAG
# hours of GPU on a machine that has gone down mid-run: the attack appends each
# image's record as it finishes and restarts from there
for attempt in 1 2 3 4 5 6 7 8 9 10; do
  if [ -s "$EDIR/manifest_adv.jsonl" ] && \
     [ "$(wc -l < "$EDIR/manifest_adv.jsonl")" -ge 100 ]; then break; fi
  echo "=== ensemble attack, attempt $attempt $(date +%H:%M:%S)"
  # two resident models plus the dose's float32 temporaries fragment the caching
  # allocator badly enough to cost a factor of three in step time
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  $PY code/attacks/attack_ens.py --model "$MODEL" \
      --manifest data/nips17/manifest_main.jsonl --out_dir "$EDIR" \
      --objective targeted --eps 4 --steps 200 --members 2 --dose 0.036 \
      --dose_seed 7 --limit 100 --tag "$ETAG" \
      >> "$LOG/ens_attack_B.log" 2>&1 || echo "interrupted: ensemble attack"
done
for tgt in released nf4vis nf4both nf4lm; do
  out="results/raw/eval/main/$ETAG--on-$tgt-adv.jsonl"
  [ -s "$out" ] && [ "$(wc -l < "$out")" -ge 100 ] && { echo "skip $tgt"; continue; }
  echo "=== ensemble eval on $tgt $(date +%H:%M:%S)"
  if [ "$tgt" = released ]; then
    args=(--kind released --variant none)
  else
    args=(--kind nf4 --variant "${tgt#nf4}")
  fi
  $PY code/eval/run_version.py --model "$MODEL" "${args[@]}" --tag "$tgt" \
      --manifest "$EDIR/manifest_adv.jsonl" --out "$out" \
      >> "$LOG/ens_eval_$tgt.log" 2>&1 || echo "FAILED ensemble eval $tgt"
done
echo "all done $(date +%H:%M:%S)"
