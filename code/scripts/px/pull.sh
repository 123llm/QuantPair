#!/bin/bash
# Bring cluster results back, into a directory of their own.
#
# The workstation is running the same pre-experiment cells on the RTX 4080, so
# the two sets of records must not land on top of each other: the difference
# between them IS the cross-machine floor the paper reports. Cluster records go
# to results_px/ and nothing under results/ is touched.
#
#   bash code/scripts/px/pull.sh [eval|attack|logs|all]
set -u
D=/opt/quantpair
WHAT=${1:-eval}
cd "$D" || exit 1
mkdir -p results_px
SSH="ssh.exe -n -o BatchMode=yes -o ConnectTimeout=25 research-cluster"

case "$WHAT" in
  eval)   SRC="results/raw/eval results/raw/px_smoke" ;;
  attack) SRC="results/raw/attack" ;;   # images too: large, ask before using this
  logs)   SRC="results/logs logs" ;;
  all)    SRC="results results_px logs" ;;
  *) echo "usage: pull.sh [eval|attack|logs|all]"; exit 1 ;;
esac

# One ssh connection and a tar stream: many small files over this tunnel is what
# makes it hang (docs/env.md). Download direction measured at about 1.1 MB/s.
$SSH "cd HDD_POOL/quantpair && tar -cf - $SRC 2>/dev/null" > /tmp/px_pull.tar || exit 1
echo "pulled $(stat -c %s /tmp/px_pull.tar) bytes"
tar -C results_px -xf /tmp/px_pull.tar && rm -f /tmp/px_pull.tar
find results_px -name '*.jsonl' | wc -l | xargs echo "jsonl files now under results_px:"
