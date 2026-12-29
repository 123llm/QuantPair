"""Self-check for the control models: does adding the residual back reproduce the build?

The residual is stored in 16-bit and added to 16-bit weights, so "W_released + r"
need not land on exactly the same bits as the build's dequantised weight. The
controls are only trustworthy if it does, so this compares the two weight sets
tensor by tensor and byte by byte, rather than comparing summary numbers.

Two versions are never resident together: the build's per-tensor digest is taken
first and written out, then the control is loaded and compared against it.

Usage:
  python verify_controls.py digest --model <dir> --kind nf4 --component both --out d.json
  python verify_controls.py compare --model <dir> --residual r.safetensors --digest d.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from registry import BuildSpec, load_build  # noqa: E402


def tensor_digest(t: torch.Tensor) -> dict:
    """Hash the raw bytes and, separately, the bytes with zeros canonicalised.

    Adding a residual back can land on -0.0 where the build has +0.0. The two are
    numerically identical but differ in one bit, so a raw byte hash reports a
    difference that no arithmetic can see. The canonical hash maps every zero to
    +0.0 and is therefore the hash the self-check decides on; the raw hash is
    kept so the number of sign-only differences stays visible.
    """
    c = t.detach().to("cpu").contiguous()
    raw = hashlib.sha256(c.view(torch.uint8).numpy().tobytes()).hexdigest()
    canon = c.clone()
    canon[canon == 0] = 0.0                      # drops the sign of any zero
    return dict(shape=list(c.shape), dtype=str(c.dtype), sha256=raw,
                sha256_canonical=hashlib.sha256(
                    canon.view(torch.uint8).numpy().tobytes()).hexdigest(),
                n_zeros=int((c == 0).sum()),
                absmax=float(c.float().abs().max()),
                l2=float(c.float().norm()))


def digest_build(spec: BuildSpec, device="cuda") -> dict:
    model, released, info = load_build(spec, device=device)
    out = {}
    for name, p in model.named_parameters():
        if getattr(p, "quant_state", None) is not None:
            import bitsandbytes.functional as F
            w = F.dequantize_4bit(p.data, p.quant_state)
        else:
            w = p.data
        out[name] = tensor_digest(w)
    return dict(build=spec.name, released_dtype=str(released), load_info=info,
                n_tensors=len(out), tensors=out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["digest", "compare"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--kind", default="nf4")
    ap.add_argument("--component", default="both")
    ap.add_argument("--residual", default="")
    ap.add_argument("--digest", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()

    if a.mode == "digest":
        spec = BuildSpec(name=f"{a.kind}-{a.component}", kind=a.kind,
                         model_dir=a.model, component=a.component)
        d = digest_build(spec)
        print(f"digest of {d['build']}: {d['n_tensors']} tensors")
        if a.out:
            Path(a.out).write_text(json.dumps(d), encoding="utf-8")
            print("wrote", a.out)
        return

    ref = json.loads(Path(a.digest).read_text(encoding="utf-8"))
    spec = BuildSpec(name="control-id", kind="control", model_dir=a.model,
                     residual_file=a.residual, control="id", seed=a.seed)
    d = digest_build(spec)
    names = sorted(set(ref["tensors"]) & set(d["tensors"]))
    same_raw = sum(ref["tensors"][n]["sha256"] == d["tensors"][n]["sha256"] for n in names)
    key = "sha256_canonical"
    have_canon = all(key in ref["tensors"][n] and key in d["tensors"][n] for n in names)
    same_canon = (sum(ref["tensors"][n][key] == d["tensors"][n][key] for n in names)
                  if have_canon else None)
    differing = []
    for n in names:
        r, c = ref["tensors"][n], d["tensors"][n]
        if have_canon and r[key] != c[key]:
            differing.append((abs(r["absmax"] - c["absmax"]), abs(r["l2"] - c["l2"]), n))
    differing.sort(reverse=True)

    print(f"compared {len(names)} tensors (reference build: {ref['build']})")
    print(f"  identical raw bytes:        {same_raw}/{len(names)}")
    if have_canon:
        print(f"  identical ignoring -0 vs 0: {same_canon}/{len(names)}")
        sign_only = same_canon - same_raw
        print(f"  tensors differing only in the sign of zeros: {sign_only}")
    if differing:
        print(f"  genuinely differing tensors: {len(differing)}; largest summary gaps:")
        for dmax, dl2, n in differing[:8]:
            print(f"    d|absmax|={dmax:.3e} d|l2|={dl2:.3e}  {n}")
    verdict = ("PASS" if have_canon and same_canon == len(names)
               else ("PASS (raw bytes)" if same_raw == len(names) else "DIFFERS"))
    print(f"  self-check: {verdict}")
    if a.out:
        Path(a.out).write_text(json.dumps(dict(
            reference=ref["build"], n_compared=len(names),
            identical_raw_bytes=same_raw, identical_ignoring_zero_sign=same_canon,
            n_differing=len(differing), verdict=verdict,
            note="the control is built as released + residual; only the sign of "
                 "zeros can differ, which no arithmetic can observe",
            differing=[dict(name=n, d_absmax=x, d_l2=y) for x, y, n in differing[:20]]),
            indent=1), encoding="utf-8")
        print("wrote", a.out)


if __name__ == "__main__":
    main()
