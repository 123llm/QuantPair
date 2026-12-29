#!/bin/bash
# Keep at most MAXJOBS submitted-or-running, feeding from logs/queue.txt.
# Each line of the queue is a full sbatch argument list after "sbatch".
#
# The queue file is taken away whole at the start and only the lines that were
# NOT submitted are written back. The previous version removed a submitted line by
# matching its text, and that match silently failed: on 2026-12-09 the same
# calibration job was submitted nine times, because every job that finished found
# the line still there and queued it again. Several copies then raced on the same
# cells. Moving the file first makes a line impossible to submit twice, whatever
# it contains.
set -u
source "$HOME/HDD_POOL/quantpair/code/scripts/px/env.sh"
MAXJOBS=${MAXJOBS:-10}
Q=logs/queue.txt
touch "$Q" logs/submitted.txt

# take the queue away first; from here on this process owns those lines
PEND="$Q.taken.$$"
mv "$Q" "$PEND" 2>/dev/null || exit 0
: > "$Q"

LEFT="$Q.left.$$"
: > "$LEFT"
submitted=0
while IFS= read -r LINE || [ -n "$LINE" ]; do
  case "$LINE" in \#*|"") printf '%s\n' "$LINE" >> "$LEFT"; continue;; esac
  N=$(squeue -u "$USER" -h 2>/dev/null | wc -l)
  if [ "$N" -ge "$MAXJOBS" ]; then
    # at the limit: this line and every line after it stay queued
    printf '%s\n' "$LINE" >> "$LEFT"
    continue
  fi
  if OUT=$(eval sbatch $LINE 2>&1); then
    echo "$OUT"
    echo "$(date -Is) $OUT :: $LINE" >> logs/submitted.txt
    submitted=$((submitted + 1))
  else
    echo "sbatch refused: $OUT"
    printf '%s\n' "$LINE" >> "$LEFT"
  fi
done < "$PEND"

# put back whatever was not submitted, ahead of anything queued meanwhile
cat "$Q" >> "$LEFT" 2>/dev/null
mv "$LEFT" "$Q"
rm -f "$PEND"
echo "feed: submitted $submitted, $(grep -cv '^#\|^[[:space:]]*$' "$Q" 2>/dev/null || echo 0) still queued"
