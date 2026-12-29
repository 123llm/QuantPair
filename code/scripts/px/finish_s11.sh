#!/bin/bash
# Close out the pre-experiment and get ready for the formal run, in the order
# that matters: nothing is moved or swapped while a job might still be writing.
#
#   bash code/scripts/px/finish_s11.sh
set -u
cd "${QUANTPAIR_ROOT:-$HOME/HDD_POOL/quantpair}" || exit 1

Q=$(squeue -u "$USER" -h -o "%i %T" 2>/dev/null; echo "QUERY_OK")
if ! printf '%s' "$Q" | grep -q QUERY_OK; then
  echo "could not reach the scheduler; doing nothing"; exit 1
fi
if printf '%s' "$Q" | grep -qv QUERY_OK && [ "$(printf '%s' "$Q" | grep -cv QUERY_OK)" -gt 0 ]; then
  echo "jobs are still in flight; run this after they finish:"
  printf '%s\n' "$Q" | grep -v QUERY_OK | sed 's/^/  /'
  exit 1
fi

echo "=== 1. move the pre-experiment into the per-split layout ==="
bash code/scripts/px/relocate_s11.sh || exit 1

echo "=== 2. swap in the current code ==="
if [ ! -f code_new.tar ]; then echo "code_new.tar is not staged; push it first"; exit 1; fi
tar -xf code_new.tar && rm -f code_new.tar
find code -type f \( -name '*.py' -o -name '*.sh' \) -exec sed -i 's/\r$//' {} +
chmod +x code/scripts/px/*.sh code/scripts/*.sh 2>/dev/null
source code/scripts/px/env.sh
"$QUANTPAIR_PYTHON" -c "import sys; sys.path.insert(0,'code/builds'); import registry; \
print('  registry loads; NF4 dense replica available:', hasattr(registry, 'densify'))"

echo "=== 3. what the formal run would cost ==="
bash code/scripts/px/submit_s12.sh
