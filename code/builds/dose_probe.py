"""Measure rho -- the relative change to the vision tower's linear weights --
for every dose this paper uses, and for the NF4 build itself.

rho is the x axis of the dose-response figure, so it has to be measured once,
from the weights, before any image is evaluated. Nothing is attacked here.

Usage:
  python dose_probe.py --model <dir> --out results/builds/dose_rho_<model>.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import per_tensor_check as PT  # noqa: E402
import registry as RG  # noqa: E402
import vision_dose as VD  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--noise", default="0.25,0.5,1,2")
    ap.add_argument("--bits", default="8,6,5,4,3")
    a = ap.parse_args()

    model, released, _ = RG.load_build(
        RG.BuildSpec(name="released", kind="released", model_dir=a.model),
        device=a.device)
    pairs = VD.vision_linear_params(model)
    print(f"vision linear weights: {len(pairs)}  released dtype {released}")

    rows = []
    # simulated quantizers: rho follows from the weights, it is not chosen
    for b in [int(x) for x in a.bits.split(",") if x]:
        num = den = 0.0
        for _, p in pairs:
            w = p.detach().float()
            d = VD._rtn(w, b).to(p.dtype).float() - w
            num += float(d.pow(2).sum())
            den += float(w.pow(2).sum())
        rows.append(dict(mode="rtn", level=b, rho=round((num / den) ** 0.5, 6)))
        print(rows[-1])

    # norm-matched noise: rho is set, and measured back after the cast
    for lv in [float(x) for x in a.noise.split(",") if x]:
        gen = torch.Generator(device="cpu").manual_seed(0)
        num = den = 0.0
        for _, p in pairs:
            w = p.detach().float()
            n = torch.randn(w.shape, generator=gen, dtype=torch.float32).to(w.device)
            d = (w + n * (lv * w.norm() / (n.norm() + 1e-12))).to(p.dtype).float() - w
            num += float(d.pow(2).sum())
            den += float(w.pow(2).sum())
        rows.append(dict(mode="noise", level=lv, rho=round((num / den) ** 0.5, 6)))
        print(rows[-1])

    del model
    torch.cuda.empty_cache()

    # the real NF4 build, measured the same way
    prefixes = PT.discover_prefixes(PT.build_index(Path(a.model)))
    nf4, _, _ = RG.load_build(
        RG.BuildSpec(name="nf4vis", kind="nf4", model_dir=a.model, component="vis"),
        device=a.device)
    rel, _, _ = RG.load_build(
        RG.BuildSpec(name="released", kind="released", model_dir=a.model),
        device="cpu")
    nf4_rho = VD.measure_rho(rel, nf4)
    print("nf4 vision-only:", nf4_rho)
    rows.append(dict(mode="nf4", level=4, **nf4_rho))

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(
        dict(model=a.model, vision_linear_layers=len(pairs), rows=rows), indent=1),
        encoding="utf-8")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
