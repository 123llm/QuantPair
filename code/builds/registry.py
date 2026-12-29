"""One parameterised loader for every model version the paper compares.

Versions fall into four kinds (docs/formalization.md 1, docs/protocol.md 2):

  released    the published weights, optionally re-cast to another float format
  nf4         bitsandbytes 4-bit, with the quantised component chosen explicitly
  compressed  weights published in a compressed format (AWQ / GPTQ style),
              dequantised back into the released structure
  control     released weights plus a transform of a build's quantisation
              residual: norm-matched noise, within-group permutation, negation,
              or the residual itself as a self-check

Every build is loaded through `load_build`, and every build reports the same
inventory through `manifest`, so the per-tensor facts and the clean accuracy are
recorded the same way for all of them. All builds end up as dense tensors in the
released structure: that is the single numerical path the protocol fixes, so
builds stay comparable and every one of them can be attacked directly.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

import per_tensor_check as PT

GROUP_SIZE = 64          # bitsandbytes NF4 block size; the permutation group


@dataclass
class BuildSpec:
    name: str
    kind: str                      # released | nf4 | compressed | control
    model_dir: str = ""
    # Weights to compare against. For an nf4 or control build this is the same
    # directory, because the build is made from it at load time. A compressed
    # build is a SEPARATE checkpoint published by someone else, so it must be
    # compared against the original release -- comparing it against its own
    # files would report everything as identical and say nothing.
    reference_dir: str = ""
    component: str = "both"        # nf4 only: both | lm | vis | none
    dtype: str = "released"        # released | fp16 | fp32
    residual_file: str = ""        # control only
    control: str = ""              # control only: rand | shuf | neg | id
    seed: int = 0
    # NF4 only: run bitsandbytes' own 4-bit modules instead of the dense replica.
    # That is the path a deployment runtime executes, and the protocol compares it
    # against the dense path under gate 1 rather than mixing the two.
    native: bool = False
    notes: str = ""
    meta: dict = field(default_factory=dict)

    @property
    def reference(self) -> str:
        return self.reference_dir or self.model_dir


# --------------------------------------------------------------- released / nf4

def _released_dtype(model_dir: Path):
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(model_dir)
    dt = getattr(cfg, "torch_dtype", None) or torch.bfloat16
    return getattr(torch, dt) if isinstance(dt, str) else dt


def _load_released(model_dir: Path, dtype: str, device: str):
    from transformers import AutoModelForImageTextToText
    released = _released_dtype(model_dir)
    want = {"released": released, "fp16": torch.float16, "fp32": torch.float32}[dtype]
    m = AutoModelForImageTextToText.from_pretrained(
        model_dir, dtype=want, device_map=device if device != "cpu" else None)
    return m, released, want


def _dense_weight_count(model) -> tuple[int, int]:
    """(modules that still hold packed weights, modules with a dense .weight).

    A compressed checkpoint carries `weight_packed` / `weight_scale` instead of
    `weight`. Loading can report success while leaving the model packed, so the
    postcondition has to be checked rather than assumed.
    """
    packed = dense = 0
    for _, mod in model.named_modules():
        if hasattr(mod, "weight_packed"):
            packed += 1
            if isinstance(getattr(mod, "weight", None), torch.Tensor):
                dense += 1
    return packed, dense


def _load_compressed(model_dir: Path, device: str):
    """Load a compressed-format checkpoint dequantised into the dense structure.

    Which keyword turns the packed kernels off has moved between versions, and a
    keyword the checkpoint's own config overrides is silently ignored: the load
    then succeeds and returns a packed model. So each option is tried and the
    result is accepted only if the quantised modules really expose dense weights.
    """
    from transformers import AutoModelForImageTextToText
    released = _released_dtype(model_dir)
    tried = []
    for kw in ({"run_compressed": False}, {"dequantize": True},
               {"run_compressed": False, "dequantize": True}, {}):
        qc = None
        if kw:
            try:
                from transformers import CompressedTensorsConfig
                qc = CompressedTensorsConfig(**kw)
            except Exception as e:
                tried.append((str(kw), f"config: {type(e).__name__}: {e}"))
                continue
        try:
            m = AutoModelForImageTextToText.from_pretrained(
                model_dir, dtype=released,
                device_map=device if device != "cpu" else None,
                **({"quantization_config": qc} if qc is not None else {}))
        except Exception as e:
            tried.append((str(kw), f"load: {type(e).__name__}: {e}"))
            continue
        packed, dense = _dense_weight_count(m)
        if packed == 0 or dense == packed:
            return m, released, dict(loaded_with=kw or "no quantization_config",
                                     packed_modules=packed, dense_weights=dense,
                                     attempts=tried)
        tried.append((str(kw), f"loaded but still packed: {dense}/{packed} dense"))
        del m
        torch.cuda.empty_cache()
    raise RuntimeError(
        f"{model_dir} loaded but never exposed dense weights; attempts: {tried}")


# ------------------------------------------------------------------- residuals

def dequantized_state(model) -> dict[str, torch.Tensor]:
    """Dense weights of a loaded build, dequantising whatever is packed."""
    out = {}
    for name, p in model.named_parameters():
        if getattr(p, "quant_state", None) is not None:
            import bitsandbytes.functional as F
            out[name] = F.dequantize_4bit(p.data, p.quant_state).detach().cpu()
        else:
            out[name] = p.data.detach().cpu()
    return out


def extract_residual(spec: BuildSpec, out_file: str, device: str = "cuda") -> dict:
    """Save r = W_build - W_released for every weight the build actually changed.

    Released weights are read lazily from the original shards, so only one model
    is resident. Tensors that come out bit-identical are skipped: they carry no
    residual, and recording that fact is the per-tensor check's job.
    """
    model_dir = Path(spec.model_dir)
    index = PT.build_index(Path(spec.reference))
    model, released, _ = load_build(spec, device=device)

    # one parameter at a time: holding the whole dense state plus the residual
    # would need more host memory than this machine has
    cache: dict = {}
    res, skipped, missing = {}, 0, 0
    for name, p in model.named_parameters():
        ref = PT.read_ref(index, name, cache)
        if ref is None:
            missing += 1
            continue
        if getattr(p, "quant_state", None) is not None:
            import bitsandbytes.functional as F
            w = F.dequantize_4bit(p.data, p.quant_state).detach().float().cpu()
        else:
            w = p.data.detach().float().cpu()
        r = w - ref.float().reshape(w.shape)
        del w
        if float(r.abs().max()) == 0.0:
            skipped += 1
            continue
        # float32, not 16-bit: the difference of two bfloat16 values is exact in
        # float32, so adding it back in float32 and rounding to bfloat16 returns
        # the build's weight bit for bit. Storing the residual in 16 bits instead
        # left a ~3e-8 residue wherever the build's weight was exactly zero.
        res[name] = r.to(torch.float32)
    del model
    torch.cuda.empty_cache()
    Path(out_file).parent.mkdir(parents=True, exist_ok=True)
    save_file(res, out_file, metadata=dict(
        build=spec.name, model_dir=str(model_dir),
        reference_dir=str(spec.reference), kind=spec.kind,
        component=spec.component, n_residual=str(len(res)),
        n_bit_identical=str(skipped), n_without_reference=str(missing)))
    return dict(file=out_file, n_residual=len(res), n_bit_identical=skipped,
                n_without_reference=missing,
                total_mib=round(sum(v.numel() * 2 for v in res.values()) / 2**20, 1))


def _transform(r: torch.Tensor, kind: str, gen: torch.Generator) -> torch.Tensor:
    if kind == "id":
        return r
    if kind == "neg":
        return -r
    if kind == "rand":
        n = torch.randn(r.shape, generator=gen, dtype=torch.float32)
        scale = r.float().norm() / (n.norm() + 1e-12)       # match the layer's norm
        return n * scale
    if kind == "shuf":
        flat = r.reshape(-1).float()
        pad = (-flat.numel()) % GROUP_SIZE
        if pad:
            flat = torch.cat([flat, torch.zeros(pad)])
        g = flat.reshape(-1, GROUP_SIZE)
        idx = torch.argsort(torch.rand(g.shape, generator=gen), dim=1)
        g = torch.gather(g, 1, idx)
        flat = g.reshape(-1)[: r.numel()]
        return flat.reshape(r.shape)
    raise ValueError(kind)


def _apply_control(model, spec: BuildSpec):
    gen = torch.Generator().manual_seed(spec.seed)
    params = dict(model.named_parameters())
    applied, norms = 0, []
    with safe_open(spec.residual_file, framework="pt") as f:
        for name in f.keys():
            if name not in params:
                continue
            r = f.get_tensor(name)
            t = _transform(r, spec.control, gen)
            p = params[name]
            with torch.no_grad():
                # add in float32, then round once: casting the residual to the
                # parameter's dtype first would discard it where the sum is small
                p.copy_((p.detach().float().cpu() + t.float()).to(p.dtype).to(p.device))
            applied += 1
            norms.append((float(r.float().norm()), float(t.float().norm())))
    ratio = (sum(b for _, b in norms) / sum(a for a, _ in norms)) if norms else float("nan")
    return dict(tensors_modified=applied, norm_ratio_applied_over_residual=round(ratio, 6))


# ------------------------------------------------------------------- load_build

def densify(model) -> int:
    """Replace every bitsandbytes 4-bit module with a dense Linear holding its
    dequantized weight, and return how many were replaced.

    This is how an NF4 build is put on the same numerical path as every other
    build (docs/protocol.md 2). It is exact rather than approximate: the weight
    written into the dense module is precisely what the 4-bit module would have
    produced inside its own forward, so the build's numbers are untouched and
    only the kernels change. Doing it in memory avoids writing a float32 residual
    per component, which came to 16 GB for one of them.
    """
    import bitsandbytes.functional as BF
    import torch.nn as nn
    n = 0
    for parent in list(model.modules()):
        for child_name, child in list(parent.named_children()):
            w = getattr(child, "weight", None)
            qs = getattr(w, "quant_state", None)
            if qs is None:
                continue
            dense = BF.dequantize_4bit(w.data, qs)
            lin = nn.Linear(dense.shape[1], dense.shape[0],
                            bias=child.bias is not None,
                            device=dense.device, dtype=dense.dtype)
            with torch.no_grad():
                lin.weight.copy_(dense)
                if child.bias is not None:
                    lin.bias.copy_(child.bias)
            setattr(parent, child_name, lin)
            del dense
            n += 1
    torch.cuda.empty_cache()
    return n


def load_build(spec: BuildSpec, device: str = "cuda"):
    """Return (model, released_dtype, info).

    The protocol evaluates every build on one numerical path: the quantized
    weights are dequantized into dense float tensors and loaded back into the
    released structure (docs/protocol.md 2), so a difference between builds comes
    from the weights and not from which kernels ran. The published formats are
    loaded that way, and an NF4 build is too WHEN a residual file for that
    component is given: adding the residual back to the release reproduces the
    build's weights exactly (verify_controls.py checks this, 713 / 713) while
    keeping ordinary dense Linear modules.

    Without a residual file an NF4 build keeps bitsandbytes' own 4-bit modules,
    which dequantize inside every forward. That is the path a device would run,
    not the path the protocol compares on, so `info` always records which one was
    used and the two are compared under gate 1.
    """
    model_dir = Path(spec.model_dir)
    if spec.kind == "released":
        m, released, want = _load_released(model_dir, spec.dtype, device)
        return m, released, dict(kind="released", run_dtype=str(want))
    if spec.kind == "nf4":
        prefixes = PT.discover_prefixes(PT.build_index(model_dir))
        m, released, sk = PT.load_model(model_dir, spec.component, device, prefixes)
        if spec.native:
            return m, released, dict(kind="nf4", component=spec.component,
                                     path="native bitsandbytes 4-bit modules",
                                     skip_modules=sk)
        n = densify(m)
        return m, released, dict(kind="nf4", component=spec.component,
                                 path="dense replica (4-bit modules replaced)",
                                 densified_modules=n, skip_modules=sk)
    if spec.kind == "compressed":
        m, released, info = _load_compressed(model_dir, device)
        return m, released, dict(kind="compressed", **info)
    if spec.kind == "control":
        if not spec.residual_file or not spec.control:
            raise ValueError("a control build needs residual_file and control")
        m, released, _ = _load_released(model_dir, "released", device)
        info = _apply_control(m, spec)
        return m, released, dict(kind="control", control=spec.control, seed=spec.seed, **info)
    raise ValueError(spec.kind)


# --------------------------------------------------------------------- manifest

def manifest(spec: BuildSpec, device: str = "cuda", max_examples: int = 8) -> dict:
    """The per-build inventory S7 requires: what is quantised, what is bit-identical."""
    model_dir = Path(spec.model_dir)
    index = PT.build_index(Path(spec.reference))
    model, released, info = load_build(spec, device=device)
    cache: dict = {}
    groups: dict[str, dict] = {}
    changed_examples = []
    for name, p in model.named_parameters():
        grp = PT.group_of(name)
        g = groups.setdefault(grp, dict(tensors=0, packed=0, bit_identical=0,
                                        max_abs_diff=0.0, no_reference=0))
        g["tensors"] += 1
        packed = getattr(p, "quant_state", None) is not None
        g["packed"] += int(packed)
        ref = PT.read_ref(index, name, cache)
        if ref is None:
            g["no_reference"] += 1
            continue
        if packed:
            import bitsandbytes.functional as F
            w = F.dequantize_4bit(p.data, p.quant_state)
        else:
            w = p.data
        d = float((w.detach().float().cpu().reshape(-1)
                   - ref.float().reshape(-1)).abs().max())
        g["max_abs_diff"] = max(g["max_abs_diff"], d)
        if d == 0.0:
            g["bit_identical"] += 1
        elif len(changed_examples) < max_examples:
            changed_examples.append(dict(name=name, max_abs_diff=d))
    del model
    torch.cuda.empty_cache()
    return dict(build=spec.name, spec=dict(kind=spec.kind, component=spec.component,
                                           dtype=spec.dtype, control=spec.control,
                                           seed=spec.seed, model_dir=str(model_dir),
                                           notes=spec.notes),
                load_info=info, released_dtype=str(released),
                groups=groups, changed_examples=changed_examples)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="print a build's manifest")
    ap.add_argument("--model", required=True)
    ap.add_argument("--reference", default="", help="checkpoint to compare against; defaults to --model")
    ap.add_argument("--kind", required=True, choices=["released", "nf4", "compressed", "control"])
    ap.add_argument("--component", default="both")
    ap.add_argument("--dtype", default="released")
    ap.add_argument("--control", default="")
    ap.add_argument("--residual_file", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    spec = BuildSpec(name=a.name or f"{a.kind}-{a.component}{a.control}",
                     kind=a.kind, model_dir=a.model, reference_dir=a.reference,
                     component=a.component,
                     dtype=a.dtype, control=a.control,
                     residual_file=a.residual_file, seed=a.seed)
    man = manifest(spec)
    print(json.dumps(man, indent=1)[:4000])
    if a.out:
        Path(a.out).write_text(json.dumps(man, indent=1), encoding="utf-8")
        print("wrote", a.out)
