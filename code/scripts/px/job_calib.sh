#!/bin/bash
# The calibration split, for fitting the task-level criterion's threshold.
#
# The threshold is fitted to 200 records the researcher labels by hand
# (docs/protocol.md 5, code/eval/judge_sheet.py). The sheet only needs records
# that span the decision boundary, so this runs the two groups that produce them
# -- the direct arm on the primary objective, and the clean cells -- not the whole
# matrix. The calibration split's records must never be mixed with the main
# split's, which is why the split now names the output directory.
#
#   sbatch -p a100x --gpus=1 --time=04:00:00 -o logs/calib_%j.out \
#       code/scripts/px/job_calib.sh <shards>
set -u
source "$HOME/HDD_POOL/quantpair/code/scripts/px/env.sh"
# The variable below is NOT called GROUPS. GROUPS is a bash built-in holding the
# caller's group ids; assigning to it is ignored, so "$GROUPS" stayed at the
# account's group ID. This can silently select an empty set of jobs.
#
# Order matters: the clean group reads the released attack cell's clean manifest,
# so the transfer group, which builds it, has to run first.
N=${CALIB_SHARDS:-4}
CALIB_GROUPS="transfer clean"
mkdir -p results/logs logs

echo "job $SLURM_JOB_ID on $(hostname): calibration split, $N shards"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# The direct arm ran on 2026-12-09 and is complete. What was missing is any
# released-precision output: the judge threshold is fitted on these records and
# then applied to every build, and the released build is one side of every paired
# comparison, so fitting it on quantized builds alone leaves it uncalibrated
# exactly where it matters (docs/decisions.md 48, corrected).
for G in $CALIB_GROUPS; do
  echo "=== group $G ==="
  pids=()
  for ((S=0; S<N; S++)); do
    "$QUANTPAIR_PYTHON" code/scripts/run_matrix.py --model A --run \
        --split calib --group "$G" --shard "$S" --nshards "$N" \
        > "results/logs/calib_${G}_shard_${S}_of_${N}.log" 2>&1 &
    pids+=($!)
    sleep 20
  done
  fail=0
  for p in "${pids[@]}"; do wait "$p" || fail=$((fail+1)); done
  echo "group $G: $fail of ${#pids[@]} shards returned non-zero"
done
echo "CALIB_DONE $SLURM_JOB_ID"
