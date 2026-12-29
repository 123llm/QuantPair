# The 5080 laptop's environment. Sourced by every run there.
#
# The interpreter is the one already staged on this machine for another project
# and is used READ-ONLY -- nothing is installed into it, because that project's
# reproducibility depends on it. Every version this project cares about matches
# the workstation exactly: torch 2.13.0+cu130, transformers 5.14.1,
# bitsandbytes 0.49.2, safetensors 0.8.0, numpy 2.5.1, accelerate 1.14.0. The
# interpreter itself is 3.12.9 against the workstation's 3.14.4, which does not
# change floating-point arithmetic; the smoke test checks agreement item by item
# rather than taking that on trust.
export QUANTPAIR_ROOT="$HOME/quantpair"
export QUANTPAIR_PYTHON="$HOME/quantpair/.venv/bin/python"
export QUANTPAIR_MODEL_B="$QUANTPAIR_ROOT/models/Qwen__Qwen3-VL-2B-Instruct"
# Model B's records move to this laptop as one unit; the guard in run_matrix.py
# refuses to run them on anything else.
export QUANTPAIR_GPU_B="5080"
# The manifests carry the workstation's absolute image paths; this maps them here
# without making a second copy of the manifest (code/scripts/paths.py).
export QUANTPAIR_IMAGE_FROM="/opt/quantpair/"
export QUANTPAIR_IMAGE_TO="$QUANTPAIR_ROOT"
export QUANTPAIR_SURROGATE_DIR="$QUANTPAIR_ROOT/models"
# measured by code/scripts/r5/smoke.sh; left at the workstation's 2B figure until
# then so the cost estimate is not silently optimistic
export QUANTPAIR_SEC_ATTACK_B=16.0
export QUANTPAIR_SEC_EVAL=1.2
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
# 16303 MiB on the card and about 900 MiB of it held by the Windows desktop, so a
# single process has roughly 15.3 GB. The 2B model with gradients fits; two
# processes do not, so model B runs one shard at a time here.
cd "$QUANTPAIR_ROOT" || exit 1
