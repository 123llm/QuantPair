#!/usr/bin/env bash
# Second-review runs on the RTX 4080, the card every model B record was produced
# on. Everything here is forward-only except the short parity check.
#
#   part 0  parity: attack_rev.py with the plain arguments must reproduce
#           attack.py's images byte for byte on this card
#   part 1  per-layer account of what NF4 does to each model's image pathway
#   part 2  the native packed path on PERTURBED images: gate 1 compared the dense
#           replica with bitsandbytes' own 4-bit modules on clean images only
#   part 3  a dose ladder on the language side, image pathway bit-identical
set -u
cd /opt/quantpair
exec 9>/tmp/quantpair_gpu.lock
flock 9
PY=.venv/bin/python
MODEL=models/Qwen__Qwen3-VL-2B-Instruct
MODEL_A=/opt/quantpair/models/Qwen__Qwen3-VL-4B-Instruct
SRC=results/raw/attack/main/B-released-targeted-eps4-s0
LOG=results/logs
mkdir -p "$LOG" results/rev2 results/raw/eval/rev2

# ------------------------------------------------------------------ part 0
PD=results/raw/attack/rev2/parity-B-s200
if [ ! -s "$PD/attack_log.jsonl" ]; then
  echo "=== parity $(date +%H:%M:%S)"
  $PY code/attacks/attack_rev.py --model "$MODEL" --manifest data/nips17/manifest_main.jsonl \
      --out_dir "$PD" --members released --eps 4 --steps 200 --limit 6 \
      > "$LOG/rev2_parity.log" 2>&1 || echo "FAILED parity attack"
  $PY code/attacks/attack_rev.py --model "$MODEL" --manifest data/nips17/manifest_main.jsonl \
      --out_dir "$PD" --limit 6 --merge >> "$LOG/rev2_parity.log" 2>&1
fi
$PY - <<'EOF'
import json
a = {json.loads(l)["item_id"]: json.loads(l)["png_sha256"]
     for l in open("results/raw/attack/main/B-released-targeted-eps4-s0/attack_log.jsonl") if l.strip()}
b = [json.loads(l) for l in open("results/raw/attack/rev2/parity-B-s200/attack_log.jsonl") if l.strip()]
same = sum(a[r["item_id"]] == r["png_sha256"] for r in b)
print(f"parity: {same}/{len(b)} images byte-identical to attack.py's")
json.dump(dict(n=len(b), identical=same), open("results/rev2/parity.json", "w"))
EOF

# ------------------------------------------------------------------ part 1
for pair in "B:$MODEL" "A:$MODEL_A"; do
  tag=${pair%%:*}; mdl=${pair#*:}
  [ -s "results/rev2/rho_layers_$tag.json" ] && continue
  echo "=== rho per layer, model $tag $(date +%H:%M:%S)"
  $PY code/builds/rho_layers.py --model "$mdl" --out "results/rev2/rho_layers_$tag.json" \
      > "$LOG/rev2_rho_$tag.log" 2>&1 || echo "FAILED rho $tag"
done

cell () {   # out want manifest args...
  local out=$1 want=$2 man=$3; shift 3
  if [ -s "$out" ] && [ "$(wc -l < "$out")" -ge "$want" ]; then echo "skip $(basename "$out")"; return; fi
  echo "=== $(basename "$out") $(date +%H:%M:%S)"
  $PY code/eval/run_version.py --model "$MODEL" "$@" --manifest "$man" --out "$out" \
      --limit "$want" > "$LOG/rev2_$(basename "$out" .jsonl).log" 2>&1 || echo "FAILED $(basename "$out")"
}

# ------------------------------------------------------------------ part 2
for v in vis both lm; do
  cell "results/raw/eval/rev2/B-released-targeted-eps4-s0--on-nf4${v}native-adv.jsonl" 600 \
       "$SRC/manifest_adv.jsonl" --kind nf4 --variant "$v" --native --tag "nf4${v}-native"
done

# ------------------------------------------------------------------ part 3
for lv in 0.02 0.04 0.07 0.10 0.15; do
  name=lmnoise${lv#0.}
  cell "results/raw/eval/rev2/B-released-targeted-eps4-s0--on-$name-adv.jsonl" 600 \
       "$SRC/manifest_adv.jsonl" --kind visdose --dose_scope language --dose_mode noise \
       --dose_level "$lv" --seed 0 --tag "$name"
  cell "results/raw/eval/rev2/B-released-targeted-eps4-s0--on-$name-clean.jsonl" 200 \
       "$SRC/manifest_clean.jsonl" --kind visdose --dose_scope language --dose_mode noise \
       --dose_level "$lv" --seed 0 --tag "$name"
done
for bits in 8 6 5; do
  name=lmrtn$bits
  cell "results/raw/eval/rev2/B-released-targeted-eps4-s0--on-$name-adv.jsonl" 600 \
       "$SRC/manifest_adv.jsonl" --kind visdose --dose_scope language --dose_mode rtn \
       --dose_level "$bits" --seed 0 --tag "$name"
  cell "results/raw/eval/rev2/B-released-targeted-eps4-s0--on-$name-clean.jsonl" 200 \
       "$SRC/manifest_clean.jsonl" --kind visdose --dose_scope language --dose_mode rtn \
       --dose_level "$bits" --seed 0 --tag "$name"
done
echo "all local parts done $(date +%H:%M:%S)"
