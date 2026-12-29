"""Map GGUF tensor names to checkpoint names, dequantise, and check the result.

GGUF renames everything (`blk.0.attn_q.weight` for `…layers.0.self_attn.q_proj.weight`)
and stores 2-D weights transposed, so comparing a GGUF file against the released
checkpoint needs an explicit mapping. Nothing here is inferred silently: every
mapped tensor is checked against the reference shape, and anything unmapped or
mismatched is reported rather than skipped.

What the check is for: the vision file ships in 16-bit float, and float16 carries
more mantissa bits than the bfloat16 the model is released in, so if the vision
tower really is unquantised then almost every element must come back exactly
equal, with deviations only at magnitudes float16 cannot represent. That is a
sharp prediction, and this script tests it.

Usage:
  python gguf_map.py --lm <lm.gguf> --vision <mmproj.gguf> --reference <ckpt dir> \
      [--out report.json] [--limit 0]
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

# ---- name mapping, written out rather than guessed ----------------------------
LANG_BLOCK = {
    "attn_q.weight": "self_attn.q_proj.weight",
    "attn_k.weight": "self_attn.k_proj.weight",
    "attn_v.weight": "self_attn.v_proj.weight",
    "attn_output.weight": "self_attn.o_proj.weight",
    "attn_q_norm.weight": "self_attn.q_norm.weight",
    "attn_k_norm.weight": "self_attn.k_norm.weight",
    "attn_norm.weight": "input_layernorm.weight",
    "ffn_norm.weight": "post_attention_layernorm.weight",
    "ffn_up.weight": "mlp.up_proj.weight",
    "ffn_gate.weight": "mlp.gate_proj.weight",
    "ffn_down.weight": "mlp.down_proj.weight",
}
LANG_TOP = {
    "token_embd.weight": "model.language_model.embed_tokens.weight",
    "output_norm.weight": "model.language_model.norm.weight",
    "output.weight": "lm_head.weight",
}
VIS_BLOCK = {
    "attn_qkv.weight": "attn.qkv.weight", "attn_qkv.bias": "attn.qkv.bias",
    "attn_out.weight": "attn.proj.weight", "attn_out.bias": "attn.proj.bias",
    "ffn_up.weight": "mlp.linear_fc1.weight", "ffn_up.bias": "mlp.linear_fc1.bias",
    "ffn_down.weight": "mlp.linear_fc2.weight", "ffn_down.bias": "mlp.linear_fc2.bias",
    "ln1.weight": "norm1.weight", "ln1.bias": "norm1.bias",
    "ln2.weight": "norm2.weight", "ln2.bias": "norm2.bias",
}
VIS_DEEPSTACK = {
    "fc1.weight": "linear_fc1.weight", "fc1.bias": "linear_fc1.bias",
    "fc2.weight": "linear_fc2.weight", "fc2.bias": "linear_fc2.bias",
    "norm.weight": "norm.weight", "norm.bias": "norm.bias",
}
# the two projector tensors are numbered, not named, in GGUF
VIS_MM = {"0": "model.visual.merger.linear_fc1", "2": "model.visual.merger.linear_fc2"}
VIS_TOP = {
    "v.post_ln.weight": "model.visual.merger.norm.weight",
    "v.post_ln.bias": "model.visual.merger.norm.bias",
    "v.position_embd.weight": "model.visual.pos_embed.weight",
    "v.patch_embd.bias": "model.visual.patch_embed.proj.bias",
}
# GGUF numbers the deepstack mergers by the block they attach to (here 5, 11, 17)
# while the checkpoint numbers them 0, 1, 2. The mapping is by sorted order and is
# built from the file rather than hard-coded.
DEEPSTACK_ORDER: dict[int, int] = {}
# the patch embedding is one 5-D convolution in the checkpoint and two 4-D
# tensors in GGUF (one per temporal slice); it is combined separately
PATCH_PARTS = ("v.patch_embd.weight", "v.patch_embd.weight.1")


def set_deepstack_order(names) -> None:
    """Record the GGUF deepstack indices so they can be renumbered from zero."""
    found = sorted({int(m.group(1)) for n in names
                    if (m := re.match(r"v\.deepstack\.(\d+)\.", n))})
    DEEPSTACK_ORDER.clear()
    DEEPSTACK_ORDER.update({g: i for i, g in enumerate(found)})


def map_name(name: str) -> str | None:
    if name in LANG_TOP:
        return LANG_TOP[name]
    if name in VIS_TOP:
        return VIS_TOP[name]
    if name in PATCH_PARTS:
        return "model.visual.patch_embed.proj.weight"
    m = re.fullmatch(r"blk\.(\d+)\.(.+)", name)
    if m and m.group(2) in LANG_BLOCK:
        return f"model.language_model.layers.{m.group(1)}.{LANG_BLOCK[m.group(2)]}"
    m = re.fullmatch(r"v\.blk\.(\d+)\.(.+)", name)
    if m and m.group(2) in VIS_BLOCK:
        return f"model.visual.blocks.{m.group(1)}.{VIS_BLOCK[m.group(2)]}"
    m = re.fullmatch(r"v\.deepstack\.(\d+)\.(.+)", name)
    if m and m.group(2) in VIS_DEEPSTACK:
        k = DEEPSTACK_ORDER.get(int(m.group(1)))
        if k is None:
            return None
        return f"model.visual.deepstack_merger_list.{k}.{VIS_DEEPSTACK[m.group(2)]}"
    m = re.fullmatch(r"mm\.(\d+)\.(weight|bias)", name)
    if m and m.group(1) in VIS_MM:
        return f"{VIS_MM[m.group(1)]}.{m.group(2)}"
    return None


def dequantize(t):
    """Dequantise one GGUF tensor to a float32 numpy array."""
    from gguf import quants
    qt = t.tensor_type
    qname = getattr(qt, "name", str(qt))
    if qname in ("F32", "F16", "BF16"):
        return np.asarray(t.data, dtype=np.float32), qname
    return quants.dequantize(t.data, qt).astype(np.float32), qname


def reference_index(ref_dir: Path):
    idx_file = ref_dir / "model.safetensors.index.json"
    if idx_file.exists():
        wm = json.loads(idx_file.read_text(encoding="utf-8"))["weight_map"]
        return {k: ref_dir / v for k, v in wm.items()}
    out = {}
    for shard in sorted(ref_dir.glob("*.safetensors")):
        with safe_open(shard, framework="pt") as f:
            for k in f.keys():
                out[k] = shard
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lm", required=True)
    ap.add_argument("--vision", required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--limit", type=int, default=0, help="stop after N tensors per file")
    a = ap.parse_args()

    from gguf import GGUFReader
    index = reference_index(Path(a.reference))
    handles: dict = {}
    report = {"files": {}}

    for side, path in (("language", a.lm), ("vision", a.vision)):
        r = GGUFReader(path)
        set_deepstack_order([t.name for t in r.tensors])
        rows, unmapped, mismatched = [], [], []
        patch_parts: dict[str, np.ndarray] = {}
        n = 0
        for t in r.tensors:
            if t.name in PATCH_PARTS:
                arr, _ = dequantize(t)
                patch_parts[t.name] = arr
                continue
            hf = map_name(t.name)
            if hf is None:
                unmapped.append(t.name)
                continue
            shard = index.get(hf)
            if shard is None:
                mismatched.append((t.name, hf, "no reference tensor"))
                continue
            h = handles.get(shard)
            if h is None:
                h = handles[shard] = safe_open(shard, framework="pt")
            ref = h.get_tensor(hf)
            arr, qname = dequantize(t)
            cand = [arr]
            if arr.ndim == 2:
                cand.append(arr.T)
            picked = None
            for c in cand:
                if tuple(c.shape) == tuple(ref.shape):
                    picked = c
                    break
            if picked is None and arr.size == ref.numel():
                picked = arr.reshape(tuple(ref.shape))
            if picked is None:
                mismatched.append((t.name, hf, f"shape {arr.shape} vs {tuple(ref.shape)}"))
                continue
            w = torch.from_numpy(np.ascontiguousarray(picked))
            rf = ref.float()
            d = (w - rf).abs()
            rows.append(dict(gguf=t.name, hf=hf, qtype=qname,
                             transposed=bool(picked is not arr),
                             max_abs_diff=float(d.max()),
                             exact_frac=float((d == 0).float().mean()),
                             rel_fro=float(d.norm() / (rf.norm() + 1e-12)),
                             ref_absmax=float(rf.abs().max())))
            n += 1
            if a.limit and n >= a.limit:
                break

        # the patch embedding: stack the temporal slices and compare as one tensor
        if len(patch_parts) == len(PATCH_PARTS):
            hf = "model.visual.patch_embed.proj.weight"
            shard = index.get(hf)
            if shard is not None:
                h = handles.setdefault(shard, safe_open(shard, framework="pt"))
                ref = h.get_tensor(hf)
                # the reader already returns the array in numpy order, i.e. the
                # reverse of the shape GGUF reports, so each slice is already
                # (out, in, kh, kw) and only the temporal axis has to be restored
                slices = [patch_parts[k] for k in PATCH_PARTS]
                w = np.stack(slices, axis=2)          # (out, in, temporal, kh, kw)
                if tuple(w.shape) == tuple(ref.shape):
                    d = (torch.from_numpy(np.ascontiguousarray(w)) - ref.float()).abs()
                    rows.append(dict(gguf="+".join(PATCH_PARTS), hf=hf, qtype="F16",
                                     transposed=True, max_abs_diff=float(d.max()),
                                     exact_frac=float((d == 0).float().mean()),
                                     rel_fro=float(d.norm() / (ref.float().norm() + 1e-12)),
                                     ref_absmax=float(ref.float().abs().max())))
                else:
                    mismatched.append(("+".join(PATCH_PARTS), hf,
                                       f"stacked {w.shape} vs {tuple(ref.shape)}"))

        quantised = [x for x in rows if x["qtype"] not in ("F32", "F16", "BF16")]
        plain = [x for x in rows if x["qtype"] in ("F32", "F16", "BF16")]
        print(f"\n=== {side}: {len(rows)} mapped, {len(unmapped)} unmapped, "
              f"{len(mismatched)} mismatched")
        for label, grp in (("quantised tiers", quantised), ("16/32-bit tiers", plain)):
            if not grp:
                continue
            ex = float(np.mean([x["exact_frac"] for x in grp]))
            rf = float(np.median([x["rel_fro"] for x in grp]))
            mx = max(x["max_abs_diff"] for x in grp)
            print(f"  {label:18s} n={len(grp):4d}  mean exactly-equal fraction={ex:.6f}  "
                  f"median rel.Fro={rf:.5f}  max|diff|={mx:.4e}")
        if unmapped:
            print(f"  unmapped names (first 6): {unmapped[:6]}")
        if mismatched:
            print(f"  mismatched (first 4): {mismatched[:4]}")
        report["files"][side] = dict(path=str(path), n_mapped=len(rows),
                                     unmapped=unmapped, mismatched=mismatched,
                                     tensors=rows)

    if a.out:
        Path(a.out).write_text(json.dumps(report, indent=1), encoding="utf-8")
        print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
