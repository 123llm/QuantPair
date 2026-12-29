"""Per-tensor check: which modules does a 4-bit build actually quantize?

This is the premise of the paper's central claim (docs/innovations.md, innovation 2):
if a deployment build leaves the vision encoder alone, then the weights along the
image pathway must be bit-identical to the released precision. That is a fact to
be checked, not assumed, so this script checks it.

Method
------
Load the model once under a bitsandbytes 4-bit config, then for every parameter
compare it against the released-precision tensor read lazily from the original
safetensors files (so no second full copy is held in memory):

  * module not quantized  -> expect max |diff| == 0 (bit-identical)
  * module quantized      -> dequantize the 4-bit weight and report the error

Usage
-----
  python per_tensor_check.py --model <path> --variant both|lm|vis|none \
      [--out report.json] [--device cuda]

`--variant` selects what to skip:
  both : bitsandbytes defaults (quantizes every nn.Linear it can)
  lm   : skip the vision tower and merger -> only the language decoder is quantized
  vis  : skip the language decoder        -> only the vision tower is quantized
  none : no quantization at all (control: everything must be bit-identical)

Note: when `llm_int8_skip_modules` is passed, the automatic skip of the output
head no longer applies, so the head is named explicitly (see docs/protocol.md §2).
"""
from __future__ import annotations

import argparse
import json
import re
from collections import OrderedDict
from pathlib import Path

import torch
from safetensors import safe_open

VISION_PAT = re.compile(r"(^|\.)visual\.|(^|\.)vision_tower\.|(^|\.)merger\.|(^|\.)multi_modal_projector\.")
HEAD_PAT = re.compile(r"(^|\.)lm_head\.")


def group_of(name: str) -> str:
    if HEAD_PAT.search(name):
        return "head"
    if VISION_PAT.search(name):
        return "vision"
    return "language"


def build_index(model_dir: Path) -> dict[str, Path]:
    """Map parameter name -> safetensors shard holding it."""
    idx_file = model_dir / "model.safetensors.index.json"
    if idx_file.exists():
        wm = json.loads(idx_file.read_text(encoding="utf-8"))["weight_map"]
        return {k: model_dir / v for k, v in wm.items()}
    index = {}
    for shard in sorted(model_dir.glob("*.safetensors")):
        with safe_open(shard, framework="pt") as f:
            for k in f.keys():
                index[k] = shard
    return index


def read_ref(index, name, cache):
    shard = index.get(name)
    if shard is None:
        return None
    handle = cache.get(shard)
    if handle is None:
        handle = cache[shard] = safe_open(shard, framework="pt")
    return handle.get_tensor(name)


def discover_prefixes(index) -> dict[str, list[str]]:
    """Find the module-path prefixes of the vision and language sides.

    The skip patterns in transformers are matched with `re.match`, i.e. anchored
    at the START of the module path (or by `endswith`). A bare "visual" therefore
    does NOT match "model.visual.blocks.0.attn.qkv" and silently quantizes the
    vision tower anyway, so the prefixes must be the real ones.
    """
    # The prefixes below are read from the checkpoint's tensor names. For a model
    # whose module paths differ from its checkpoint keys (Qwen2.5-VL stores
    # "visual.blocks" and loads it as "model.visual.blocks") they match nothing,
    # the skip list is ignored without an error, and every variant becomes the
    # one that quantizes both sides. Such a model names its prefixes explicitly.
    import os
    if os.environ.get("QUANTPAIR_PREFIXES"):
        return json.loads(os.environ["QUANTPAIR_PREFIXES"])
    out = {"vision": set(), "language": set()}
    for name in index:
        pref = ".".join(name.split(".")[:2])
        side = "vision" if VISION_PAT.search(name) else "language"
        if HEAD_PAT.search(name):
            continue
        out[side].add(pref)
    return {k: sorted(v) for k, v in out.items()}


def skip_modules(variant: str, prefixes: dict[str, list[str]]):
    if variant == "lm":                       # quantize the language side only
        return prefixes["vision"] + ["lm_head"]
    if variant == "vis":                      # quantize the vision side only
        return prefixes["language"] + ["lm_head"]
    if variant == "both":
        return None                           # bitsandbytes defaults
    return "no-quant"


# which groups are expected to contain quantized tensors, per variant
EXPECTED_QUANTIZED = {"both": {"vision", "language"}, "lm": {"language"},
                      "vis": {"vision"}, "none": set()}


def load_model(model_dir: Path, variant: str, device: str, prefixes):
    from transformers import AutoConfig, AutoModelForImageTextToText, BitsAndBytesConfig
    cfg = AutoConfig.from_pretrained(model_dir)
    released = getattr(cfg, "torch_dtype", None) or torch.bfloat16
    if isinstance(released, str):
        released = getattr(torch, released)
    kw = dict(dtype=released, device_map=device if device != "cpu" else None)
    sk = skip_modules(variant, prefixes)
    if sk != "no-quant":
        qc = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",            # the default is NOT nf4 (docs/protocol.md 2)
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=released,
            llm_int8_skip_modules=sk,
        )
        kw["quantization_config"] = qc
    model = AutoModelForImageTextToText.from_pretrained(model_dir, **kw)
    return model, released, (None if sk == "no-quant" else sk)


def dequantize(param):
    """Dequantize a bitsandbytes Params4bit back to a dense tensor."""
    import bitsandbytes.functional as F
    qs = getattr(param, "quant_state", None)
    if qs is None:
        return None
    return F.dequantize_4bit(param.data, qs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--variant", default="both", choices=["both", "lm", "vis", "none"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="")
    ap.add_argument("--max_report", type=int, default=12, help="example rows per group")
    a = ap.parse_args()

    model_dir = Path(a.model)
    index = build_index(model_dir)
    prefixes = discover_prefixes(index)
    model, released, sk = load_model(model_dir, a.variant, a.device, prefixes)
    print(f"model={model_dir.name} variant={a.variant} released_dtype={released}")
    print(f"prefixes={prefixes}\nskip={sk}")

    cache: dict = {}
    rows = []
    for name, p in model.named_parameters():
        is_q = hasattr(p, "quant_state") and getattr(p, "quant_state", None) is not None
        ref = read_ref(index, name, cache)
        rec = dict(name=name, group=group_of(name), quantized=bool(is_q),
                   shape=list(p.shape), dtype=str(p.dtype))
        if ref is None:
            rec["status"] = "no-reference"
        else:
            cur = dequantize(p) if is_q else p.data
            if cur is None:
                rec["status"] = "dequant-failed"
            else:
                cur = cur.detach().to("cpu", torch.float32).reshape(-1)
                r = ref.to(torch.float32).reshape(-1)
                if cur.numel() != r.numel():
                    rec["status"] = f"shape-mismatch {cur.numel()} vs {r.numel()}"
                else:
                    d = (cur - r).abs()
                    rec["max_abs_diff"] = float(d.max())
                    rec["mean_abs_diff"] = float(d.mean())
                    rec["rel_fro"] = float(d.norm() / (r.norm() + 1e-12))
                    rec["bit_identical"] = bool(rec["max_abs_diff"] == 0.0)
                    rec["status"] = "ok"
        rows.append(rec)

    # ---- summary by group
    print("\n== summary by group ==")
    print(f"{'group':10s} {'tensors':>8s} {'quantized':>10s} {'bit-identical':>14s} {'max|diff|':>12s}")
    summary = OrderedDict()
    for grp in ("vision", "language", "head"):
        g = [r for r in rows if r["group"] == grp and r.get("status") == "ok"]
        if not g:
            continue
        nq = sum(r["quantized"] for r in g)
        nb = sum(r.get("bit_identical", False) for r in g)
        mx = max(r["max_abs_diff"] for r in g)
        summary[grp] = dict(tensors=len(g), quantized=nq, bit_identical=nb, max_abs_diff=mx)
        print(f"{grp:10s} {len(g):8d} {nq:10d} {nb:14d} {mx:12.3e}")

    # ---- guard: the skip patterns must actually have taken effect
    expected = EXPECTED_QUANTIZED[a.variant]
    got = {g for g, s in summary.items() if s["quantized"] > 0}
    ok_guard = got == expected
    print(f"\nguard: groups with quantized tensors = {sorted(got) or 'none'}; "
          f"expected {sorted(expected) or 'none'} -> {'PASS' if ok_guard else 'FAIL'}")
    if not ok_guard:
        print("  the skip patterns did not take effect as intended. In transformers the\n"
              "  patterns are matched with re.match (anchored at the start of the module\n"
              "  path) or endswith, so they must be real prefixes such as 'model.visual'.")

    bad = [r for r in rows if r.get("status") not in ("ok", None)]
    if bad:
        print(f"\n{len(bad)} tensor(s) not compared:")
        for r in bad[:a.max_report]:
            print(f"  {r['status']:24s} {r['name']}")

    # ---- the question the paper asks
    print("\n== image pathway ==")
    vis = [r for r in rows if r["group"] == "vision" and r.get("status") == "ok"]
    if vis:
        nq = sum(r["quantized"] for r in vis)
        nb = sum(r.get("bit_identical", False) for r in vis)
        if nq == 0 and nb == len(vis):
            print(f"all {len(vis)} vision-pathway tensors are bit-identical to the released precision")
        elif nq == 0:
            worst = max(vis, key=lambda r: r["max_abs_diff"])
            print(f"no vision tensor is quantized, but {len(vis)-nb} differ; "
                  f"worst {worst['max_abs_diff']:.3e} at {worst['name']}")
        else:
            qv = [r for r in vis if r["quantized"]]
            print(f"{nq}/{len(vis)} vision-pathway tensors ARE quantized; "
                  f"median rel. error {sorted(r['rel_fro'] for r in qv)[len(qv)//2]:.4f}")

    if a.out:
        Path(a.out).write_text(json.dumps(
            dict(model=str(model_dir), variant=a.variant, released_dtype=str(released),
                 skip_modules=sk, summary=summary, tensors=rows), indent=1), encoding="utf-8")
        print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
