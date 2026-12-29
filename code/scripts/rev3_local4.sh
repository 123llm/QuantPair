#!/usr/bin/env bash
# Third review round: InternVL3-2B's direct arm at 4 images per forward pass. At 8
# the dense NF4 replica plus activations filled the 16 GB card, the driver paged to
# host memory and the attack ran at 43 s an image; the 40 images done that way are
# kept aside in results/rev3_partial/ and are not used. The direct arm is a separate
# attack from the reference arm, so its batch size changes only the floating-point
# order of the batched kernels.
set -u
cd /opt/quantpair
exec 9>/tmp/quantpair_gpu.lock
flock 9
PY=.venv/bin/python
MI=models/OpenGVLab__InternVL3-2B-hf
D=results/raw/attack/rev3/I3-dirvis
EV=results/raw/eval/rev3
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export QUANTPAIR_PREFIXES='{"vision": ["model.vision_tower", "model.multi_modal_projector"], "language": ["model.language_model"]}'
if [ ! -s $D/attack_log.jsonl ]; then
  $PY code/attacks/attack_rev.py --model $MI --manifest data/nips17/manifest_main448.jsonl --out_dir $D \
      --tag I3-dirvis --batch 4 --limit 300 --eps 4 --steps 200 --objective targeted --members nf4vis \
      > results/logs/rev3_I3-dirvis_attack.log 2>&1 || { echo "FAILED attack I3-dirvis"; exit 1; }
  $PY code/attacks/attack_rev.py --model $MI --manifest data/nips17/manifest_main448.jsonl --out_dir $D \
      --limit 300 --merge >> results/logs/rev3_I3-dirvis_attack.log 2>&1 || { echo "FAILED merge"; exit 1; }
fi
for b in nf4vis released; do
  out=$EV/I3-dirvis--on-$b-adv.jsonl
  [ -s $out ] && continue
  case $b in nf4vis) args="--kind nf4 --variant vis";; released) args="--kind released --variant none";; esac
  $PY code/eval/run_version.py --model $MI $args --tag $b --manifest $D/manifest_adv.jsonl --limit 300 \
      --out $out.part > results/logs/rev3_I3-dirvis.$b.adv.log 2>&1 && mv $out.part $out || echo "FAILED eval $b"
done
echo "I3-dirvis done $(date +%H:%M:%S)"
