"""rho_V and rho_L of the simulated W8A8 build's weight rounding (CPU, no model load).

The W8A8 build rounds every targeted nn.Linear weight to 8 bits with one scale
per output channel (code/builds/w8a8.py, QuantLinear). Its weight change on the
image pathway is computed here the same way rho_layers.py computes the NF4 one:
over the image pathway's linear weights, position table excluded. What this
number cannot carry is the build's per-token activation rounding, which changes
no weight.

  python code/builds/rho_w8a8.py --model <release dir> --out results/rev3/rho_w8a8_A.json
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch
from safetensors import safe_open

VISION_PAT = re.compile(r"(^|\.)visual\.|(^|\.)vision_tower\.|(^|\.)merger\.|(^|\.)multi_modal_projector\.")


def linear_weight_names(model_dir: Path):
    """Names of nn.Linear weights, read from the model built on the meta device."""
    import torch.nn as nn
    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoModelForImageTextToText
    cfg = AutoConfig.from_pretrained(model_dir)
    with init_empty_weights():
        m = AutoModelForImageTextToText.from_config(cfg)
    vis, lang = [], []
    for name, mod in m.named_modules():
        if not isinstance(mod, nn.Linear) or name.endswith("lm_head"):
            continue
        (vis if VISION_PAT.search(name + ".") else lang).append(name + ".weight")
    return vis, lang


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--bits", type=int, default=8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = Path(a.model)
    wm = json.loads((d / "model.safetensors.index.json").read_text())["weight_map"]
    vis, lang = linear_weight_names(d)
    qmax = 2 ** (a.bits - 1) - 1
    res = {}
    handles = {}
    for side, names in (("vision", vis), ("language", lang)):
        num = den = 0.0
        missing = 0
        for n in names:
            key = n if n in wm else None
            if key is None:
                missing += 1
                continue
            f = handles.setdefault(wm[key], safe_open(d / wm[key], framework="pt"))
            w = f.get_tensor(key).float()
            scale = (w.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / qmax)
            # the build stores the scale in the release dtype, then rounds
            scale = scale.to(torch.bfloat16).float()
            q = (torch.round(w / scale).clamp(-qmax - 1, qmax) * scale).to(torch.bfloat16).float()
            num += float((q - w).pow(2).sum())
            den += float(w.pow(2).sum())
        res[side] = dict(layers=len(names) - missing, missing=missing,
                         rho=(num / den) ** 0.5 if den else None)
        print(side, res[side], flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(dict(model=d.name, bits=a.bits, **res), indent=1))


if __name__ == "__main__":
    main()
