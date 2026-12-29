#!/usr/bin/env bash
# Third review round: the per-layer NF4 account of InternVL3-2B's image pathway
# (vision tower and projector), so its NF4 build sits on the rho_V axis.
set -u
cd /opt/quantpair
exec 9>/tmp/quantpair_gpu.lock
flock 9
export QUANTPAIR_PREFIXES='{"vision": ["model.vision_tower", "model.multi_modal_projector"], "language": ["model.language_model"]}'
[ -s results/rev2/rho_layers_I.json ] || .venv/bin/python code/builds/rho_layers.py \
    --model models/OpenGVLab__InternVL3-2B-hf --out results/rev2/rho_layers_I.json \
    > results/logs/rev3_rho_I.log 2>&1 || echo "FAILED rho I"
echo "rho I done $(date +%H:%M:%S)"
