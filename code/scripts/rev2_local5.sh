#!/usr/bin/env bash
# A third model with a different vision encoder, on the RTX 4080: one
# self-contained unit. Qwen2.5-VL-3B-Instruct has its own image encoder (patch 14,
# rotary position encoding, no position table) and its own decoder generation, so
# it is not a third copy of the Qwen3-VL tower. 200 formal-split images.
set -u
cd /opt/quantpair
exec 9>/tmp/quantpair_gpu.lock
flock 9
PY=.venv/bin/python
MODEL=/opt/quantpair/models/Qwen__Qwen2.5-VL-3B-Instruct
LOG=results/logs
N=200
ATK=results/raw/attack/rev2
EV=results/raw/eval/rev2
MAN=data/nips17/manifest_main308.jsonl
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# module paths of this model, which its checkpoint keys do not give (see
# per_tensor_check.discover_prefixes); the evaluation log of every NF4 cell prints
# how many modules were densified, and the three variants must differ in it
export QUANTPAIR_PREFIXES='{"vision": ["model.visual"], "language": ["model.language_model"]}'

# This model's processor resamples a 299x299 source to 308x308 in floating point
# and overshoots [0,1] slightly, so the image it feeds is not an 8-bit image and
# the pixel-space round trip is inexact (3e-3). The sources are therefore
# resampled to 308x308 once, as 8-bit files, and the processor passes them through.
mkdir -p data/nips17/res308
$PY - <<'PYEOF'
import json
from pathlib import Path
from PIL import Image
items = [json.loads(l) for l in open("data/nips17/manifest_main.jsonl") if l.strip()][:200]
out = []
for it in items:
    p = Path("data/nips17/res308") / (it["item_id"] + ".png")
    if not p.exists():
        Image.open(it["image"]).convert("RGB").resize((308, 308), Image.BICUBIC).save(p, format="PNG")
    out.append(dict(it, image=str(p.resolve()), original_299=it["image"]))
Path("data/nips17/manifest_main308.jsonl").write_text(
    "\n".join(json.dumps(x, ensure_ascii=False) for x in out), encoding="utf-8")
print("308 manifest:", len(out))
PYEOF

# fail fast: eight images, twenty steps, both member kinds
$PY code/attacks/attack_rev.py --model "$MODEL" --manifest $MAN --out_dir /tmp/qp_c3_smoke \
    --members released --batch 4 --rt_tol 6e-3 --limit 8 --steps 20 > "$LOG/rev2_C3_smoke.log" 2>&1 || { echo "SMOKE FAILED"; exit 1; }
echo "smoke ok $(date +%H:%M:%S): $(tail -1 $LOG/rev2_C3_smoke.log)"

[ -s results/rev2/rho_layers_C.json ] || $PY code/builds/rho_layers.py --model "$MODEL" \
    --out results/rev2/rho_layers_C.json > "$LOG/rev2_rho_C.log" 2>&1 || echo "FAILED rho C"

attack () {   # tag members
  local d="$ATK/$1"
  if [ ! -s "$d/attack_log.jsonl" ]; then
    echo "=== attack $1 $(date +%H:%M:%S)"
    $PY code/attacks/attack_rev.py --model "$MODEL" --manifest $MAN --out_dir "$d" --tag "$1" \
        --members "$2" --eps 4 --steps 200 --batch 4 --rt_tol 6e-3 --limit $N > "$LOG/rev2_$1_attack.log" 2>&1 || echo "FAILED attack $1"
    $PY code/attacks/attack_rev.py --model "$MODEL" --manifest $MAN --out_dir "$d" --limit $N --merge \
        >> "$LOG/rev2_$1_attack.log" 2>&1 || echo "FAILED merge $1"
  fi
}
cell () {   # tag build which args...
  local tag=$1 b=$2 which=$3; shift 3
  local out="$EV/$tag--on-$b-$which.jsonl"
  [ -s "$out" ] && [ "$(wc -l < "$out")" -ge $N ] && return
  echo "=== $tag on $b $which $(date +%H:%M:%S)"
  $PY code/eval/run_version.py --model "$MODEL" "$@" --tag "$b" --manifest "$ATK/$tag/manifest_$which.jsonl" \
      --out "$out" > "$LOG/rev2_$tag.$b.$which.log" 2>&1 || echo "FAILED $tag $b $which"
}
builds () {  # tag which
  cell "$1" released "$2" --kind released --variant none
  cell "$1" nf4vis   "$2" --kind nf4 --variant vis
  cell "$1" nf4both  "$2" --kind nf4 --variant both
  cell "$1" nf4lm    "$2" --kind nf4 --variant lm
  for b in 8 5 4; do cell "$1" "rtn$b" "$2" --kind visdose --dose_scope vislinear --dose_mode rtn --dose_level $b --seed 0; done
  for lv in 0.05 0.095; do cell "$1" "noise${lv#0.}" "$2" --kind visdose --dose_scope vislinear --dose_mode noise --dose_level $lv --seed 0; done
}
attack C3-s200 released
builds C3-s200 adv
builds C3-s200 clean
attack C3-dirvis nf4vis
cell C3-dirvis nf4vis adv --kind nf4 --variant vis
cell C3-dirvis released adv --kind released --variant none
echo "third model done $(date +%H:%M:%S)"
