"""How much of a build's weight change falls on the image pathway.

The weight-space controls of docs/protocol.md 2 are built from the residual of the
NF4 build that quantizes BOTH components, so they disturb the vision tower as well
as the language decoder, and by the same relative amount the NF4 build does. That
is what makes them a floor for a vision-quantized build and NOT a floor for a
language-only build, and it is a property of the residual file, measurable without
running anything.

Reports, per side (vision pathway / language side):
    ||r||_F / ||W||_F   over the tensors the build changed
so that a control can be placed on the same axis as the dose-response builds.

Usage:
  python residual_split.py --residual data/residuals/nf4both_4b_f32.safetensors \
      --reference <release dir> --out results/builds/residual_split_4b.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import torch
from safetensors import safe_open

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "builds"))
import per_tensor_check as PT  # noqa: E402

VISION_PAT = re.compile(r"(^|\.)visual\.|(^|\.)vision_tower\.|(^|\.)merger\.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--residual", required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    index = PT.build_index(Path(a.reference))
    cache: dict = {}
    acc = {"vision": [0.0, 0.0, 0], "language": [0.0, 0.0, 0]}
    with safe_open(a.residual, framework="pt") as f:
        for name in f.keys():
            ref = PT.read_ref(index, name, cache)
            if ref is None:
                continue
            r = f.get_tensor(name).float()
            w = ref.float().reshape(r.shape)
            side = "vision" if VISION_PAT.search(name) else "language"
            acc[side][0] += float(r.pow(2).sum())
            acc[side][1] += float(w.pow(2).sum())
            acc[side][2] += 1
            del r, w
            if len(cache) > 4:
                cache.clear()

    out = {s: dict(tensors=int(v[2]), rho=round((v[0] / v[1]) ** 0.5, 6),
                   residual_norm=round(v[0] ** 0.5, 3))
           for s, v in acc.items()}
    tot_r = sum(v[0] for v in acc.values()) ** 0.5
    out["vision_share_of_residual_norm"] = round(acc["vision"][0] ** 0.5 / tot_r, 4)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(dict(residual=a.residual, **out), indent=1),
                           encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
