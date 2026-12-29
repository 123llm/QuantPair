#!/usr/bin/env bash
# Call rev3_runtime.sh until its marker appears (WSL has gone down mid-run before).
cd /opt/quantpair
for i in $(seq 1 30); do
  bash code/scripts/rev3_runtime.sh
  [ -f results/raw/runtime600/done.marker ] && break
  sleep 30
done
