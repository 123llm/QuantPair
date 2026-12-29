#!/usr/bin/env bash
# Third review round, on the RTX 4080. Three self-contained units; every arm of a
# comparison is produced and evaluated here, at one batch size per unit, so no
# gap crosses a card.
#
#   B3  model B (Qwen3-VL-2B), 256x256 sources
#       B3-letter   the attack aimed at a named wrong option, the scoring rule's
#                   own target (600 images), and its direct arm on the NF4
#                   vision-only build (300 images)
#       B3-z0 / B3-r1..r3
#                   the primary attack regenerated four times on 200 images: zero
#                   start and three random starts, which is the run-to-run spread
#                   the image bootstrap does not contain
#   I3  InternVL3-2B-hf (InternViT-300M encoder, MLP projector, Qwen2.5 decoder),
#       448x448 sources, the primary attack on 300 images, its direct arm on the
#       NF4 vision-only build, and three doses on its vision linear weights
#
#   bash code/scripts/rev3_local.sh            # all units, resumable
set -u
cd /opt/quantpair
exec 9>/tmp/quantpair_gpu.lock
flock 9
PY=.venv/bin/python
LOG=results/logs
ATK=results/raw/attack/rev3
EV=results/raw/eval/rev3
mkdir -p $ATK $EV $LOG
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

declare -A BUILD=(
  [released]="--kind released --variant none"
  [nf4vis]="--kind nf4 --variant vis"
  [nf4both]="--kind nf4 --variant both"
  [nf4lm]="--kind nf4 --variant lm"
  [rtn8]="--kind visdose --dose_scope vislinear --dose_mode rtn --dose_level 8 --seed 0"
  [rtn5]="--kind visdose --dose_scope vislinear --dose_mode rtn --dose_level 5 --seed 0"
  [noise095]="--kind visdose --dose_scope vislinear --dose_mode noise --dose_level 0.095 --seed 0"
)

attack () {   # model manifest batch tag n "extra args"
  local d="$ATK/$4"
  if [ ! -s "$d/attack_log.jsonl" ]; then
    echo "=== attack $4 $(date +%H:%M:%S)"
    $PY code/attacks/attack_rev.py --model "$1" --manifest "$2" --out_dir "$d" --tag "$4" \
        --batch "$3" --limit "$5" --eps 4 --steps 200 $6 > "$LOG/rev3_$4_attack.log" 2>&1 \
        || { echo "FAILED attack $4"; return 1; }
    $PY code/attacks/attack_rev.py --model "$1" --manifest "$2" --out_dir "$d" --limit "$5" --merge \
        >> "$LOG/rev3_$4_attack.log" 2>&1 || { echo "FAILED merge $4"; return 1; }
  fi
}

evaluate () {   # model tag build which n
  local out="$EV/$2--on-$3-$4.jsonl"
  [ -s "$out" ] && return 0
  echo "    eval $2 on $3 ($4) $(date +%H:%M:%S)"
  $PY code/eval/run_version.py --model "$1" ${BUILD[$3]} --tag "$3" \
      --manifest "$ATK/$2/manifest_$4.jsonl" --limit "$5" --out "$out.part" \
      > "$LOG/rev3_$2.$3.$4.log" 2>&1 && mv "$out.part" "$out" || echo "FAILED eval $2 $3 $4"
}

MB=models/Qwen__Qwen3-VL-2B-Instruct
MI=models/OpenGVLab__InternVL3-2B-hf
M256=data/nips17/manifest_main.jsonl
M448=data/nips17/manifest_main448.jsonl

# ---- B3: the attack aimed at the scoring rule's own target
attack $MB $M256 16 B3-letter 600 "--objective letter --members released" && {
  for b in released nf4vis nf4both nf4lm; do evaluate $MB B3-letter $b adv 600; done
  for b in released nf4vis; do evaluate $MB B3-letter $b clean 600; done
}

# ---- I3: a model from another family
if [ -s $MI/model.safetensors ] || ls $MI/model-*.safetensors > /dev/null 2>&1; then
  export QUANTPAIR_PREFIXES='{"vision": ["model.vision_tower", "model.multi_modal_projector"], "language": ["model.language_model"]}'
  attack $MI $M448 8 I3-s200 300 "--objective targeted --members released" && {
    for b in released nf4vis nf4both nf4lm rtn8 rtn5 noise095; do
      evaluate $MI I3-s200 $b adv 300; evaluate $MI I3-s200 $b clean 300; done
  }
  attack $MI $M448 8 I3-dirvis 300 "--objective targeted --members nf4vis" && {
    for b in released nf4vis; do evaluate $MI I3-dirvis $b adv 300; done
  }
  unset QUANTPAIR_PREFIXES
else
  echo "InternVL3-2B not downloaded yet: unit I3 skipped"
fi

# ---- B3: direct arm of the letter attack
attack $MB $M256 16 B3-letdir 300 "--objective letter --members nf4vis" && {
  for b in released nf4vis; do evaluate $MB B3-letdir $b adv 300; done
}

# ---- B3: the primary attack regenerated four times
attack $MB $M256 16 B3-z0 200 "--objective targeted --members released"
for s in 1 2 3; do
  attack $MB $M256 16 B3-r$s 200 "--objective targeted --members released --init random --seed $s"
done
for t in B3-z0 B3-r1 B3-r2 B3-r3; do
  for b in released nf4vis nf4lm; do evaluate $MB $t $b adv 200; done
done
echo "rev3 done $(date +%H:%M:%S)"
