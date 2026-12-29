#!/bin/bash
# Spread the transfer arm's evaluations across several cards.
#
# They are 31 independent cells that one shard would otherwise run one after
# another, which on a contended node takes hours. Each cell reads the images its
# attack already wrote, so once that attack is finished they can run anywhere.
#
# Two things must hold before this is safe, and both are checked: the attack's
# images and manifest must be complete, and the shard that owns them must no
# longer be running -- two processes writing the same evaluation file is how
# records get silently mixed.
#
#   bash code/scripts/px/s11_evals_parallel.sh <shard-job-id> [jobs]
set -u
source "$HOME/HDD_POOL/quantpair/code/scripts/px/env.sh"
JOB=${1:?the job id of the shard that owns the released attack}
JOBS=${2:-4}
A=results/raw/attack/A-released-targeted-eps4-s0
WANT=$(grep -c . data/nips17/manifest_probe.jsonl)

n_img=$(ls "$A/images" 2>/dev/null | wc -l)
n_man=$(grep -c . "$A/manifest_adv.jsonl" 2>/dev/null || echo 0)
echo "attack images $n_img / $WANT, manifest $n_man / $WANT"
if [ "$n_img" -lt "$WANT" ] || [ "$n_man" -lt "$WANT" ]; then
  echo "the attack is not finished; nothing submitted"; exit 1
fi
if squeue -j "$JOB" -h 2>/dev/null | grep -q .; then
  echo "job $JOB still holds these files; scancel it first, then re-run"; exit 1
fi

TARGETS=(released nf4both nf4lm nf4vis awq gptq w8a8 mid mneg mrand0 mrand1 mrand2 \
         mshuf0 mshuf1 mshuf2 mhalf_store mhalf_arith)
per=$(( (${#TARGETS[@]} + JOBS - 1) / JOBS ))
mkdir -p logs
for ((j = 0; j < JOBS; j++)); do
  slice=("${TARGETS[@]:$((j * per)):$per}")
  [ ${#slice[@]} -eq 0 ] && continue
  # anchored on the released source: the other shards are still writing their own
  # attack directories, and an evaluation must not go looking in one of those
  rx=$(printf -- "^A-released-targeted-eps4-s0--on-%s-|" "${slice[@]}"); rx=${rx%|}
  sbatch -p a100x --gpus=1 --time=02:00:00 -o "logs/s11ev_${j}_%j.out" \
    code/scripts/px/job_shard.sh 0 1 1 --split probe --pre --stage eval \
    --only "$rx" --keep_going
done
squeue -u "$USER" -h | wc -l | xargs echo "jobs in flight:"
