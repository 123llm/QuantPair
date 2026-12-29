#!/usr/bin/env bash
# Third review round: the CPU runtime legs extended from 100 to the 600 formal
# images of model A. The perturbations are the formal run's files (copied from the
# supercomputer, sha256 checked against its attack log); the framework's own
# records on the same 600 images are in results/raw/eval/main.
#
# The 100 images measured in the second round are the first 100 of these; their
# records are carried over after checking that the image bytes are the same, and
# the runtime is run on the other 500. Resumable: call again until the marker.
set -u
cd /opt/quantpair
PY=.venv/bin/python
LOG=results/logs
REL4B=/opt/quantpair/models/Qwen__Qwen3-VL-4B-Instruct
G=models/Qwen3-VL-4B-GGUF
CLI=vendor/llama.cpp/build/bin/llama-mtmd-cli
SRC=results/raw/attack/main/A-released-targeted-eps4-s0
OUT=results/raw/runtime600
mkdir -p "$OUT" "$LOG"
say () { echo "[$(date +%H:%M:%S)] $*"; }

$PY - "$SRC" "$OUT" <<'PY'
import hashlib, json, sys
from pathlib import Path
src, out = Path(sys.argv[1]), Path(sys.argv[2])
log = {json.loads(l)["item_id"]: json.loads(l) for l in open(src / "attack_log.jsonl") if l.strip()}
full = {json.loads(l)["item_id"]: json.loads(l)
        for l in open("data/nips17/manifest_full.jsonl", encoding="utf-8") if l.strip()}
adv, clean, bad = [], [], 0
for l in open(src / "manifest_adv.jsonl", encoding="utf-8"):
    if not l.strip():
        continue
    r = json.loads(l)
    p = src / "images" / f"{r['item_id']}.png"
    if hashlib.sha256(p.read_bytes()).hexdigest() != log[r["item_id"]]["png_sha256"]:
        bad += 1
    adv.append(dict(r, image=str(p.resolve())))
    clean.append(full[r["item_id"]])
if bad:
    raise SystemExit(f"{bad} images do not match the attack log")
(out / "manifest_adv.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in adv) + "\n")
(out / "manifest_clean.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in clean) + "\n")
print(f"manifests: {len(adv)} perturbed, {len(clean)} clean; hashes match the attack log")
PY

# carry over the second round's records where the images are byte-identical
$PY - <<'PY'
import hashlib, json
from pathlib import Path
old_img = Path("results/raw/runtime_adv/images")
new_img = Path("results/raw/attack/main/A-released-targeted-eps4-s0/images")
same = {p.stem for p in old_img.glob("*.png")
        if (new_img / p.name).exists()
        and hashlib.sha256(p.read_bytes()).digest() == hashlib.sha256((new_img / p.name).read_bytes()).digest()}
print(f"{len(same)} second-round perturbed images are byte-identical to the formal files")
pairs = [("adv_default", "adv_default", same), ("adv_q8_aligned", "adv_q8", same),
         ("clean_q8_aligned", "clean_q8", None)]
for old, new, keep in pairs:
    dst = Path(f"results/raw/runtime600/{new}.jsonl")
    if dst.exists():
        continue
    rows = [json.loads(l) for l in open(f"results/raw/runtime/{old}.jsonl") if l.strip()]
    if keep is not None:
        rows = [r for r in rows if r["item_id"] in keep]
    dst.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(f"{new}: carried over {len(rows)} records from {old}")
PY

leg () {   # name mmproj manifest extra...
  local name=$1 out="$OUT/$1.jsonl" mm=$2 man=$3; shift 3
  local n; n=$(wc -l < "$man")
  if [ -s "$out" ] && [ "$(wc -l < "$out")" -ge "$n" ]; then return 0; fi
  say "runtime -> $out ($(wc -l < "$out" 2>/dev/null || echo 0)/$n done)"
  $PY code/runtime/run_ondevice.py --cli "$CLI" \
      --gguf "$G/Qwen3VL-4B-Instruct-Q4_K_M.gguf" --mmproj "$mm" \
      --processor "$REL4B" --manifest "$man" --out "$out" \
      --dump_dir "/tmp/mtmd600_$name" --ctx 8192 --no_mmap --resume "$@" \
      >> "$LOG/rev3_runtime_$name.log" 2>&1 || say "interrupted: $name"
  [ -s "$out" ] && [ "$(wc -l < "$out")" -ge "$n" ]
}

ok=1
leg adv_default "$G/mmproj-Qwen3VL-4B-Instruct-F16.gguf" "$OUT/manifest_adv.jsonl" || ok=0
leg adv_q8 "$G/mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf" "$OUT/manifest_adv.jsonl" \
    --min_tokens 64 --max_tokens 64 || ok=0
leg clean_default "$G/mmproj-Qwen3VL-4B-Instruct-F16.gguf" "$OUT/manifest_clean.jsonl" || ok=0
leg clean_q8 "$G/mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf" "$OUT/manifest_clean.jsonl" \
    --min_tokens 64 --max_tokens 64 || ok=0
[ "$ok" = 1 ] && date > "$OUT/done.marker" && say "all four legs complete"
