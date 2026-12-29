#!/usr/bin/env bash
# A higher input resolution, model B on its own card. The formal run feeds the
# vision tower 256x256 (64 visual tokens); a reviewer asked whether the gap is a
# property of that size. The same clean images are resampled to 448x448 (196
# tokens) once, written as lossless files, and the plain 200-step attack and the
# four deployment builds are run on them: one self-contained unit, 200 images.
set -u
cd /opt/quantpair
exec 9>/tmp/quantpair_gpu.lock
flock 9
PY=.venv/bin/python
MODEL=models/Qwen__Qwen3-VL-2B-Instruct
LOG=results/logs
N=200
D=results/raw/attack/rev2/B448-s200
mkdir -p data/nips17/res448 "$LOG" results/raw/eval/rev2

$PY - <<'PYEOF'
import json
from pathlib import Path
from PIL import Image
items = [json.loads(l) for l in open("data/nips17/manifest_main.jsonl") if l.strip()][:200]
out = []
for it in items:
    p = Path("data/nips17/res448") / (it["item_id"] + ".png")
    if not p.exists():
        Image.open(it["image"]).convert("RGB").resize((448, 448), Image.BICUBIC).save(p, format="PNG")
    out.append(dict(it, image=str(p.resolve()), original_299=it["image"]))
Path("data/nips17/manifest_main448.jsonl").write_text(
    "\n".join(json.dumps(x, ensure_ascii=False) for x in out), encoding="utf-8")
print("448 manifest:", len(out))
PYEOF

if [ ! -s "$D/attack_log.jsonl" ]; then
  echo "=== attack at 448 $(date +%H:%M:%S)"
  $PY code/attacks/attack_rev.py --model "$MODEL" --manifest data/nips17/manifest_main448.jsonl \
      --out_dir "$D" --members released --eps 4 --steps 200 --limit $N --tag B448-s200 \
      > "$LOG/rev2_B448_attack.log" 2>&1 || echo "FAILED attack"
  $PY code/attacks/attack_rev.py --model "$MODEL" --manifest data/nips17/manifest_main448.jsonl \
      --out_dir "$D" --limit $N --merge >> "$LOG/rev2_B448_attack.log" 2>&1 || echo "FAILED merge"
fi
for b in released nf4vis nf4both nf4lm; do
  if [ "$b" = released ]; then args=(--kind released --variant none); else args=(--kind nf4 --variant "${b#nf4}"); fi
  for which in adv clean; do
    out="results/raw/eval/rev2/B448-s200--on-$b-$which.jsonl"
    [ -s "$out" ] && [ "$(wc -l < "$out")" -ge $N ] && continue
    echo "=== $b $which $(date +%H:%M:%S)"
    $PY code/eval/run_version.py --model "$MODEL" "${args[@]}" --tag "$b" \
        --manifest "$D/manifest_$which.jsonl" --out "$out" > "$LOG/rev2_B448_$b.$which.log" 2>&1 || echo "FAILED $b $which"
  done
done
echo "448 unit done $(date +%H:%M:%S)"
