"""Per-layer account of how much NF4 changes the image pathway.

The dose axis of the paper is one number per build,

    rho = sqrt( sum_l ||W'_l - W_l||_F^2 / sum_l ||W_l||_F^2 ),

and the same NF4 settings give 0.036 on one encoder and 0.095 on another. A
single aggregate cannot say why, so this script writes the per-layer terms: each
vision linear weight's own relative error, its share of the denominator, and two
properties of the weight that decide how well a block-wise absmax quantizer fits
it -- the excess kurtosis of its entries and the mean ratio of a block's largest
entry to its root-mean-square.

  python rho_layers.py --model <dir> --out <json>
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import registry as RG  # noqa: E402
import vision_dose as VD  # noqa: E402

GROUP = 64


def kind_of(name: str) -> str:
    for pat, k in ((r"merger", "merger"), (r"attn.*qkv|attn\.(q|k|v)_proj|self_attn\.(q|k|v)", "attn qkv"),
                   (r"attn.*proj|out_proj", "attn out"), (r"fc1|linear_fc1|mlp\.0", "mlp in"),
                   (r"fc2|linear_fc2|mlp\.2", "mlp out")):
        if re.search(pat, name):
            return k
    return "other"


def block_stats(w: torch.Tensor):
    flat = w.reshape(-1).float()
    n = flat.numel() - flat.numel() % GROUP
    g = flat[:n].reshape(-1, GROUP)
    crest = (g.abs().amax(1) / (g.pow(2).mean(1).sqrt() + 1e-20)).mean()
    z = (flat - flat.mean()) / (flat.std() + 1e-20)
    return float(crest), float(z.pow(4).mean() - 3.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    m, _, _ = RG.load_build(RG.BuildSpec(name="released", kind="released", model_dir=a.model),
                            device=a.device)
    ref, two_d = {}, []
    for name, p in m.named_parameters():
        if VD.VISION_PAT.search(name) and p.ndim >= 2:
            two_d.append((name, tuple(p.shape)))
    for name, p in VD.vision_linear_params(m):
        ref[name] = p.detach().float().cpu()
    del m
    torch.cuda.empty_cache()

    q, _, info = RG.load_build(RG.BuildSpec(name="nf4vis", kind="nf4", model_dir=a.model,
                                            component="vis"), device=a.device)
    rows, num, den = [], 0.0, 0.0
    for name, p in VD.vision_linear_params(q):
        w = ref[name]
        d = p.detach().float().cpu() - w
        n2, w2 = float(d.pow(2).sum()), float(w.pow(2).sum())
        crest, kurt = block_stats(w)
        r4 = VD._rtn(w, 4) - w
        rows.append(dict(name=name, kind=kind_of(name), shape=list(w.shape),
                         rel_err=round((n2 / w2) ** 0.5, 6), err_sq=n2, norm_sq=w2,
                         bit_identical=bool(float(d.abs().max()) == 0.0),
                         block_crest=round(crest, 4), excess_kurtosis=round(kurt, 4),
                         rel_err_rtn4=round((float(r4.pow(2).sum()) / w2) ** 0.5, 6)))
        num += n2
        den += w2
    changed = [r for r in rows if not r["bit_identical"]]
    num_c = sum(r["err_sq"] for r in changed)
    den_c = sum(r["norm_sq"] for r in changed)
    by_kind = {}
    for r in rows:
        k = by_kind.setdefault(r["kind"], dict(layers=0, err_sq=0.0, norm_sq=0.0, rel=[], crest=[], kurt=[]))
        k["layers"] += 1
        k["err_sq"] += r["err_sq"]
        k["norm_sq"] += r["norm_sq"]
        k["rel"].append(r["rel_err"])
        k["crest"].append(r["block_crest"])
        k["kurt"].append(r["excess_kurtosis"])
    kinds = {k: dict(layers=v["layers"], rho=round((v["err_sq"] / v["norm_sq"]) ** 0.5, 6),
                     share_of_norm=round(v["norm_sq"] / den, 4),
                     share_of_error=round(v["err_sq"] / num, 4) if num else 0.0,
                     median_rel_err=round(sorted(v["rel"])[len(v["rel"]) // 2], 6),
                     mean_block_crest=round(sum(v["crest"]) / len(v["crest"]), 4),
                     mean_excess_kurtosis=round(sum(v["kurt"]) / len(v["kurt"]), 4))
             for k, v in by_kind.items()}
    rel = sorted(r["rel_err"] for r in changed)
    summary = dict(
        model=a.model, build_info={k: str(v)[:200] for k, v in info.items()},
        vision_weights_ndim_ge2=len(two_d),
        vision_non2d=[n for n, s in two_d if len(s) != 2],
        vision_linear_weights=len(rows), changed_by_nf4=len(changed),
        unchanged=[r["name"] for r in rows if r["bit_identical"]],
        rho_all_linear=round((num / den) ** 0.5, 6),
        rho_changed_only=round((num_c / den_c) ** 0.5, 6) if den_c else None,
        per_layer_rel_err=dict(min=rel[0], median=rel[len(rel) // 2], max=rel[-1]) if rel else None,
        rho_rtn4_all_linear=round((sum((r["rel_err_rtn4"] ** 2) * r["norm_sq"] for r in rows) / den) ** 0.5, 6),
        by_kind=kinds)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(dict(summary=summary, layers=rows), indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
