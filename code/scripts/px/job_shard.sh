#!/bin/bash
# One job, one A100, several shards of the matrix in parallel on that card.
#
#   sbatch -p a100x --gpus=1 --time=HH:MM:SS -o logs/%j.out \
#       code/scripts/px/job_shard.sh <first_shard> <shards_here> <shards_total> [extra args]
#
# Billing is per card-second, so every job carries --time and the shard count is
# chosen so the card's 80 GB holds all of its processes at once. A cell that is
# already complete is skipped, so a job that times out or is preempted is simply
# resubmitted: nothing is recomputed.
set -u
# Slurm copies the submitted script to a scratch path, so $0 says nothing about
# where the project is; the project root is fixed on this account.
source "$HOME/HDD_POOL/quantpair/code/scripts/px/env.sh"
FIRST=${1:?first shard}
HERE=${2:?shards in this job}
TOTAL=${3:?shards in all}
shift 3
mkdir -p results/logs logs

echo "job $SLURM_JOB_ID on $(hostname): shards $FIRST..$((FIRST+HERE-1)) of $TOTAL"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

pids=()
for ((k=0; k<HERE; k++)); do
  S=$((FIRST+k))
  "$QUANTPAIR_PYTHON" code/scripts/run_matrix.py --model A --run \
      --shard "$S" --nshards "$TOTAL" "$@" \
      > "results/logs/px_shard_${S}_of_${TOTAL}.log" 2>&1 &
  pids+=($!)
  sleep 20                     # stagger the model loads so they do not collide
done
echo "started ${#pids[@]} shards"

fail=0
for p in "${pids[@]}"; do
  wait "$p" || fail=$((fail+1))
done
echo "shards finished, $fail of ${#pids[@]} returned non-zero"

# Hand the next queued job its slot as soon as this one ends (the account allows
# ten submitted-or-running jobs at a time, so a queue is needed rather than one
# big submit).
[ -x code/scripts/px/feed.sh ] && code/scripts/px/feed.sh || true
echo "JOB_DONE $SLURM_JOB_ID"
