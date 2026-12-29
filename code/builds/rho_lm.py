"""rho_L: how much NF4 changes the decoder's linear weights, the language-side
counterpart of rho_layers.py.

  python rho_lm.py --model <dir> --out <json>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import registry as RG  # noqa: E402
import vision_dose as VD  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
m, _, _ = RG.load_build(RG.BuildSpec(name="released", kind="released", model_dir=a.model))
ref = {n: p.detach().float().cpu() for n, p in VD.language_linear_params(m)}
del m
torch.cuda.empty_cache()
q, _, _ = RG.load_build(RG.BuildSpec(name="nf4lm", kind="nf4", model_dir=a.model, component="lm"))
num = den = 0.0
rel = []
for n, p in VD.language_linear_params(q):
    d = p.detach().float().cpu() - ref[n]
    num += float(d.pow(2).sum())
    den += float(ref[n].pow(2).sum())
    rel.append((float(d.pow(2).sum()) / float(ref[n].pow(2).sum())) ** 0.5)
rel.sort()
out = dict(model=a.model, language_linear_weights=len(rel), rho=round((num / den) ** 0.5, 6),
           per_layer=dict(min=round(rel[0], 6), median=round(rel[len(rel) // 2], 6), max=round(rel[-1], 6)))
Path(a.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
print(out)
