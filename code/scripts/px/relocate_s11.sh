#!/bin/bash
# Move the S11 records into the per-split layout, once its jobs have finished.
#
# S11 was launched before results were separated by split, so its files sit
# directly under results/raw/{attack,eval}. The analysis scripts now read
# results/raw/{attack,eval}/<split>/..., and a formal run on the main split would
# otherwise write over a pre-experiment file of the same name.
#
# It also records which numerical path those records came from: S11 ran the NF4
# builds through bitsandbytes' own 4-bit modules, while the formal run uses the
# dense replica. The two agree item for item (results/builds/gate1_nf4*.txt), but
# the provenance belongs next to the data rather than in someone's memory.
set -u
cd "${QUANTPAIR_ROOT:-$HOME/HDD_POOL/quantpair}" || exit 1
# A failed squeue returns nothing, which looks exactly like "no jobs left". That
# would move files out from under a job that is still writing them, so the query
# has to prove it ran before its emptiness means anything.
Q=$(squeue -u "$USER" -h -o "%i %T %M" 2>/dev/null; echo "QUERY_OK")
case "$Q" in
  QUERY_OK) ;;                                  # ran, and listed nothing
  *) echo "jobs are still in flight; run this after they finish"
     echo "$Q" | grep -v QUERY_OK | sed "s/^/  /"
     exit 1 ;;
esac
if ! printf '%s' "$Q" | grep -q QUERY_OK; then
  echo "could not reach the scheduler; refusing to move anything"
  exit 1
fi
mkdir -p results/raw/attack/probe results/raw/eval/probe
moved=0
for d in results/raw/attack/A-*; do
  [ -d "$d" ] || continue
  mv "$d" results/raw/attack/probe/ && moved=$((moved + 1))
done
for f in results/raw/eval/*.jsonl; do
  [ -f "$f" ] || continue
  mv "$f" results/raw/eval/probe/ && moved=$((moved + 1))
done
cat > results/raw/eval/probe/PROVENANCE.txt <<'TXT'
These records are the S11 pre-experiment on the probe split, model A, on the
cluster's A100s. The NF4 builds here ran bitsandbytes' own 4-bit modules, which
dequantize inside every forward; the formal run uses the dense replica the
protocol compares on (docs/protocol.md, 2026-12-09 append record). Gate 1 for
this family compares the two paths directly: results/builds/gate1_nf4*.txt.

Pre-experiment numbers are not paper results (protocol 7, S11).
TXT
echo "moved $moved items into the probe layout"
ls results/raw/attack/probe | head -8
