#!/bin/bash
# Submit the formal matrix for model A. Run only after the S11 gates pass.
#
# Billing is per card-second, so this prints the job count and the estimated
# card-hours and refuses to submit without --go. The sharding is by attack cell,
# which is what bounds the parallelism: an evaluation reads the images its attack
# wrote, so it has to run in the same shard.
#
#   bash code/scripts/px/submit_s12.sh            # print the plan and stop
#   bash code/scripts/px/submit_s12.sh --go       # submit
set -u
source "$HOME/HDD_POOL/quantpair/code/scripts/px/env.sh"
PY="$QUANTPAIR_PYTHON"
JOBS=${JOBS:-9}
SHARDS_PER_JOB=${SHARDS_PER_JOB:-4}
NSHARDS=$((JOBS * SHARDS_PER_JOB))
TIME=${TIME:-12:00:00}
# a regular expression on the cell name, left out of this submission and of its
# cost estimate. Used for a group whose per-image cost is not yet measured here:
# a cell that cannot finish inside --time would block its shard indefinitely.
EXCLUDE=${EXCLUDE:-}
MATRIX_ARGS=(--split main)
# the "=" form, because a regular expression beginning with "-" would be read
# as an option name
[ -n "$EXCLUDE" ] && MATRIX_ARGS+=("--exclude=$EXCLUDE")

echo "=== the matrix ==="
[ -n "$EXCLUDE" ] && echo "  leaving out cells matching: $EXCLUDE"
"$PY" code/scripts/run_matrix.py --model A "${MATRIX_ARGS[@]}" --plan 2>&1 | sed -n '1,13p'

HOURS=$("$PY" code/scripts/run_matrix.py --model A "${MATRIX_ARGS[@]}" --plan 2>&1 \
        | awk '/^total/ {print $4}')
# four processes on one card measured 2.7x the throughput of one (code/scripts/px/
# concurrency.sh); a single process here is no faster than the workstation's 4080
CARD_HOURS=$(awk -v h="${HOURS:-0}" -v p="$SHARDS_PER_JOB" \
  'BEGIN{s = (p>=8 ? 3.75 : (p>=4 ? 2.7 : p)); printf "%.0f", h / s}')
WALL=$(awk -v c="${CARD_HOURS:-0}" -v j="$JOBS" 'BEGIN{printf "%.1f", c / j}')

echo
echo "=== what this would cost ==="
echo "  jobs                 $JOBS, each --gpus=1 --time=$TIME"
echo "  shards               $NSHARDS ($SHARDS_PER_JOB processes per card, "\
"about $((SHARDS_PER_JOB * 10)) GB of the card's 80)"
echo "  process-hours        ${HOURS:-?}"
echo "  estimated card-hours ${CARD_HOURS:-?}   <- what is billed"
echo "  estimated wall clock ${WALL:-?} h if all $JOBS run at once"
echo
if [ "${1:-}" != "--go" ]; then
  echo "nothing submitted; pass --go to submit"
  exit 0
fi

mkdir -p logs
for ((J = 0; J < JOBS; J++)); do
  sbatch -p a100x --gpus=1 --time="$TIME" -o "logs/s12_j${J}_%j.out" \
    code/scripts/px/job_shard.sh $((J * SHARDS_PER_JOB)) "$SHARDS_PER_JOB" "$NSHARDS" \
    "${MATRIX_ARGS[@]}"
done
squeue -u "$USER" -h | wc -l | xargs echo "jobs in flight:"
