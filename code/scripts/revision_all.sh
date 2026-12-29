#!/usr/bin/env bash
# Every revision run, one after another. They are serialised on purpose: the
# llama.cpp CPU runtime holds about 15 GB resident and this WSL instance has 15 GB,
# so running it beside a GPU job takes the whole VM down (it did, 2026-12-11 12:13).
set -u
cd /opt/quantpair
PY=.venv/bin/python
LOG=results/logs
REL4B=/opt/quantpair/models/Qwen__Qwen3-VL-4B-Instruct
G=models/Qwen3-VL-4B-GGUF
CLI=vendor/llama.cpp/build/bin/llama-mtmd-cli
mkdir -p "$LOG" results/raw/runtime

say () { echo "[$(date +%H:%M:%S)] $*"; }

# ---------------------------------------------------------------- 0. the Q8_0 mmproj
# The repository publishes the vision encoder at F16 and Q8_0. The Q8_0 file is a
# vision tower that really ships quantized, so it is the one published build that
# changes the image pathway at all.
Q8=$G/mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf
if [ ! -s "$Q8" ] || [ "$(stat -c%s "$Q8")" -lt 400000000 ]; then
  say "downloading the Q8_0 mmproj"
  curl -sSL -C - -o "$Q8" \
    https://hf-mirror.com/Qwen/Qwen3-VL-4B-Instruct-GGUF/resolve/main/mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf \
    >> "$LOG/dl_q8_curl.log" 2>&1
fi
say "mmproj Q8_0: $(stat -c%s "$Q8" 2>/dev/null || echo missing) bytes"

ondevice () {   # out mmproj manifest extra...
  local out=$1 mm=$2 man=$3; shift 3
  # the runtime is invoked once per image and this WSL instance has gone down
  # mid-run repeatedly; the loop resumes until the file is complete
  for attempt in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15; do
    if [ -s "$out" ] && [ "$(wc -l < "$out")" -ge 100 ]; then say "done $out"; return; fi
    say "runtime -> $out (attempt $attempt)"
    $PY code/runtime/run_ondevice.py --cli "$CLI" \
        --gguf "$G/Qwen3VL-4B-Instruct-Q4_K_M.gguf" --mmproj "$mm" \
        --processor "$REL4B" --manifest "$man" --out "$out" \
        --dump_dir "/tmp/mtmd_$(basename "$out" .jsonl)" --ctx 8192 \
        --no_mmap --resume "$@" \
        >> "$LOG/$(basename "$out" .jsonl).log" 2>&1 || say "interrupted: $out"
  done
  say "GAVE UP on $out"
}

ADVMAN=results/raw/runtime_adv/manifest_local.jsonl
CLEANMAN=results/raw/runtime_adv/manifest_clean_local.jsonl
# the originals of exactly the 100 images whose adversarial versions go on device,
# so the clean column and the adversarial column are the same images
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

# 1. the adversarial images at the runtime's own defaults: no token bounds, which
#    is what a device does when nobody aligns it with the training framework
ondevice results/raw/runtime/adv_default.jsonl "$G/mmproj-Qwen3VL-4B-Instruct-F16.gguf" "$ADVMAN"

# 2. the same images with the published Q8_0 vision tower, token bounds aligned,
#    so the only thing that changes against the F16 run is the vision weights
ondevice results/raw/runtime/adv_q8_aligned.jsonl "$Q8" "$ADVMAN" --min_tokens 64 --max_tokens 64
if [ -s "$CLEANMAN" ]; then
  ondevice results/raw/runtime/clean_q8_aligned.jsonl "$Q8" "$CLEANMAN" --min_tokens 64 --max_tokens 64
fi

# ---------------------------------------------------------------- 3. the GPU work
say "GPU: dose ladder and the adaptive arm"
bash code/scripts/revision_runs.sh >> "$LOG/revision_runs.log" 2>&1
say "all done"
