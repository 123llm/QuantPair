#!/bin/bash
# Build the NF4 residual the weight-space control builds are defined against.
#
# The controls (mrand*, mshuf*, mneg, mid) are perturbations of the difference
# between the NF4-dequantised weights and the released ones, so every one of them
# needs this file. It is 16.2 GB in float32 and the login tunnel uploads at about
# 0.5 MB/s, so it is not shipped -- it is rebuilt here from the released
# checkpoint, which is already staged, by the same script that built the
# workstation's copy.
#
# Only the "both" component is built. That is the only one the controls use
# (code/scripts/run_matrix.py RESIDUAL), and the group's storage quota is tight,
# so lm and vis are not written unless asked for.
#
#   sbatch -p a100x --gpus=1 --time=02:00:00 -o logs/residuals_%j.out \
#     code/scripts/px/residuals.sh [components]
set -u
source "$HOME/HDD_POOL/quantpair/code/scripts/px/env.sh"
COMPONENTS=${1:-both}
mkdir -p data/residuals logs
df -h . | tail -1
"$QUANTPAIR_PYTHON" code/builds/make_residuals.py --model "$QUANTPAIR_MODEL_A" \
  --out_dir data/residuals --components "$COMPONENTS" --tag 4b
ls -la data/residuals/
echo RESIDUALS_DONE
