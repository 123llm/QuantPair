#!/usr/bin/env bash
# A random-noise baseline at the surrogate arm's budget. The surrogate-ensemble
# attack runs at 16/255, four times the white-box budget, and a reviewer asked how
# much of its 0.23-0.26 error rate random noise of that size would produce on its
# own. Uniform noise in [-16, 16]/255 on the same clean images, model B.
set -u
cd /opt/quantpair
exec 9>/tmp/quantpair_gpu.lock
flock 9
PY=.venv/bin/python
MODEL=models/Qwen__Qwen3-VL-2B-Instruct
SRC=results/raw/attack/main/B-released-targeted-eps4-s0
D=results/raw/attack/rev2/B-uniform16
mkdir -p "$D/images"
$PY - <<'PYEOF'
import json
from pathlib import Path
import numpy as np
from PIL import Image
src = Path("results/raw/attack/main/B-released-targeted-eps4-s0")
out = Path("results/raw/attack/rev2/B-uniform16")
rows = []
for i, l in enumerate(open(src / "manifest_clean.jsonl")):
    if not l.strip():
        continue
    it = json.loads(l)
    a = np.array(Image.open(it["image"]).convert("RGB")).astype(np.int16)
    n = np.random.default_rng(20261212 + i).integers(-16, 17, size=a.shape)
    p = out / "images" / (it["item_id"] + ".png")
    Image.fromarray(np.clip(a + n, 0, 255).astype(np.uint8)).save(p, format="PNG")
    rows.append(dict(it, image=str(p.resolve())))
(out / "manifest_adv.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
print("noise images:", len(rows))
PYEOF
for b in released nf4vis; do
  if [ "$b" = released ]; then args=(--kind released --variant none); else args=(--kind nf4 --variant vis); fi
  out="results/raw/eval/rev2/B-uniform16--on-$b-adv.jsonl"
  [ -s "$out" ] && [ "$(wc -l < "$out")" -ge 600 ] && continue
  $PY code/eval/run_version.py --model "$MODEL" "${args[@]}" --tag "$b" \
      --manifest "$D/manifest_adv.jsonl" --out "$out" > "results/logs/rev2_uniform16_$b.log" 2>&1 || echo "FAILED $b"
done
echo "uniform16 done $(date +%H:%M:%S)"
