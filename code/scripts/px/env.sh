# Cluster-side environment. Sourced by every job script.
#
# The interpreter and libraries are the ones already staged on this account for
# another project; they are used READ-ONLY and nothing is installed into them,
# because that project's reproducibility depends on them. The version table is in
# docs/env.md: transformers, bitsandbytes, safetensors, numpy and accelerate are
# the same versions as the workstation; torch is the same version built for CUDA
# 12.6, which this cluster's driver requires.
export QUANTPAIR_ROOT="$HOME/HDD_POOL/quantpair"
export QUANTPAIR_PYTHON="$HOME/HDD_POOL/quantpair/.venv/bin/python"
export QUANTPAIR_MODEL_A="$HOME/HDD_POOL/quantpair/models/Qwen__Qwen3-VL-4B-Instruct"
# Model A's records move to the A100 as one unit for the formal run; the guard in
# run_matrix.py refuses to run them on anything else.
export QUANTPAIR_GPU_A="A100"
# The manifests carry the workstation's absolute image paths; this moves them
# here without making a second copy of the manifest (code/scripts/paths.py).
export QUANTPAIR_IMAGE_FROM="/opt/quantpair/"
export QUANTPAIR_IMAGE_TO="$QUANTPAIR_ROOT"
# Two packages this project needs are absent from the shared venv, and that venv
# belongs to another project so nothing is installed into it. They sit in a
# directory of our own and are put on the path here instead.
export PYTHONPATH="$QUANTPAIR_ROOT/pylib${PYTHONPATH:+:$PYTHONPATH}"
export QUANTPAIR_SURROGATE_DIR="$QUANTPAIR_ROOT/models"
# measured on this cluster's A100: 23 s per image at 200 steps for the 4B model,
# 0.8 s per evaluation (code/scripts/px/smoke.sh)
export QUANTPAIR_SEC_ATTACK_A=23.0
export QUANTPAIR_SEC_EVAL=0.8
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
cd "$QUANTPAIR_ROOT" || exit 1
