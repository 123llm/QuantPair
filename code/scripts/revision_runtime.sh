#!/usr/bin/env bash
# The three on-device legs, resumable. Each image is a separate invocation of the
# runtime, and this WSL instance has gone down repeatedly while the runtime was
# running, so every leg resumes from the records already written and the whole
# script is meant to be called again until the marker appears.
set -u
cd /opt/quantpair
PY=.venv/bin/python
LOG=results/logs
REL4B=/opt/quantpair/models/Qwen__Qwen3-VL-4B-Instruct
G=models/Qwen3-VL-4B-GGUF
CLI=vendor/llama.cpp/build/bin/llama-mtmd-cli
MARK=results/runtime_done.marker
mkdir -p "$LOG" results/raw/runtime

say () { echo "[$(date +%H:%M:%S)] $*"; }

ADVMAN=results/raw/runtime_adv/manifest_local.jsonl
CLEANMAN=results/raw/runtime_adv/manifest_clean_local.jsonl
if [ ! -s "$CLEANMAN" ]; then
  $PY - "$ADVMAN" "$CLEANMAN" <<'PY'
import json, sys
adv, out = sys.argv[1], sys.argv[2]
ids = [json.loads(l)["item_id"] for l in open(adv, encoding="utf-8") if l.strip()]
full = {json.loads(l)["item_id"]: json.loads(l)
        for l in open("data/nips17/manifest_full.jsonl", encoding="utf-8") if l.strip()}
rows = [full[i] for i in ids if i in full]
open(out, "w", encoding="utf-8").write(
    "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")
print(f"wrote {out}: {len(rows)} items")
PY
fi

leg () {   # out mmproj manifest extra...
  local out=$1 mm=$2 man=$3; shift 3
  if [ -s "$out" ] && [ "$(wc -l < "$out")" -ge 100 ]; then return 0; fi
  say "runtime -> $out ($(wc -l < "$out" 2>/dev/null || echo 0)/100 done)"
  $PY code/runtime/run_ondevice.py --cli "$CLI" \
      --gguf "$G/Qwen3VL-4B-Instruct-Q4_K_M.gguf" --mmproj "$mm" \
      --processor "$REL4B" --manifest "$man" --out "$out" \
      --dump_dir "/tmp/mtmd_$(basename "$out" .jsonl)" --ctx 8192 \
      --no_mmap --resume "$@" \
      >> "$LOG/$(basename "$out" .jsonl).log" 2>&1 || say "interrupted: $out"
  [ -s "$out" ] && [ "$(wc -l < "$out")" -ge 100 ]
}

ok=1
# 1. the adversarial images at the runtime's own defaults
leg results/raw/runtime/adv_default.jsonl "$G/mmproj-Qwen3VL-4B-Instruct-F16.gguf" "$ADVMAN" || ok=0
# 2. the published Q8_0 vision tower, token bounds aligned
leg results/raw/runtime/adv_q8_aligned.jsonl "$G/mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf" \
    "$ADVMAN" --min_tokens 64 --max_tokens 64 || ok=0
# 3. the same build on clean images, so the Q8_0 column has its own clean cell
leg results/raw/runtime/clean_q8_aligned.jsonl "$G/mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf" \
    "$CLEANMAN" --min_tokens 64 --max_tokens 64 || ok=0

if [ "$ok" = 1 ]; then
  date > "$MARK"
  say "all three legs complete"
fi
