"""A simulated weight-and-activation quantised build, implemented in the open.

Why in-house rather than a library: the protocol calls for a *simulated* static
integer build, and the one library that supports activation quantisation has to
be driven outside the normal loading path and describes itself as in maintenance
mode (literature/s2_tools/notes_tools.md). A transparent sixty-line fake-quantiser
is easier to state in the paper, uses this project's own calibration split, and
keeps every build on the single numerical path the protocol fixes.

What it does, per targeted Linear layer:
  weights      symmetric per-output-channel integer quantisation
  activations  symmetric integer quantisation, either
                 `dynamic`  per-token scale read off the activation itself (default,
                            and what deployment stacks actually ship), or
                 `static`   one scale per tensor, fixed by calibration
  gradients    straight-through: the rounding is the identity on the backward pass

The static per-tensor variant is kept because it is the textbook form, but it is
not usable here: measured on this model it drops clean accuracy to zero
(docs/feasibility.md item 23). Transformer activations carry large outliers, so a
single scale per tensor clips them; per-token scales are what make W8A8 work.

This is the only build where gradient masking can appear at all: rounding the
activations puts a step function in the forward pass, which the straight-through
estimator only approximates. The weight-only builds have exact input gradients
(docs/feasibility.md item 13), which is why the gradient-free attack is reserved
for this build.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn as nn

VISION_PAT = re.compile(r"(^|\.)visual\.|(^|\.)vision_tower\.|(^|\.)merger\.|(^|\.)multi_modal_projector\.")


class _RoundSTE(torch.autograd.Function):
    """round(x) forward, identity backward."""

    @staticmethod
    def forward(ctx, x):
        return torch.round(x)

    @staticmethod
    def backward(ctx, g):
        return g


def _fake_quant(x: torch.Tensor, scale: torch.Tensor, qmax: int) -> torch.Tensor:
    q = _RoundSTE.apply(x / scale).clamp(-qmax - 1, qmax)
    return q * scale


@dataclass
class W8A8Config:
    weight_bits: int = 8
    act_bits: int = 8
    act_mode: str = "dynamic"         # dynamic | static
    act_percentile: float = 99.9      # static mode only: calibration statistic
    component: str = "both"           # both | lm | vis
    notes: str = ""
    meta: dict = field(default_factory=dict)

    @property
    def w_qmax(self):
        return 2 ** (self.weight_bits - 1) - 1

    @property
    def a_qmax(self):
        return 2 ** (self.act_bits - 1) - 1


class QuantLinear(nn.Module):
    """Wraps an nn.Linear; quantises its weight once and its input every call."""

    def __init__(self, lin: nn.Linear, cfg: W8A8Config):
        super().__init__()
        self.cfg = cfg
        self.bias = lin.bias
        w = lin.weight.detach()
        amax = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-12)
        self.register_buffer("w_scale", (amax / cfg.w_qmax).to(w.dtype))
        self.register_buffer("weight_q", _fake_quant(w.float(), self.w_scale.float(),
                                                     cfg.w_qmax).to(w.dtype))
        self.register_buffer("act_scale", torch.zeros((), dtype=torch.float32))
        # running maximum of the per-call percentile; one scalar per layer, kept on
        # the device. Collecting raw samples and taking a global percentile at the
        # end needs tens of thousands of host transfers per image and was far too
        # slow on this machine, so the statistic is accumulated instead.
        self.register_buffer("act_stat", torch.zeros((), dtype=torch.float32))
        self.calibrating = False
        self._calls = 0

    def forward(self, x):
        if self.calibrating and self.cfg.act_mode == "static":
            with torch.no_grad():
                v = x.detach().abs().flatten().float()
                if v.numel() > 16384:
                    idx = torch.randint(0, v.numel(), (16384,), device=v.device)
                    v = v[idx]
                q = torch.quantile(v, self.cfg.act_percentile / 100.0)
                self.act_stat.copy_(torch.maximum(self.act_stat, q.to(self.act_stat.device)))
                self._calls += 1
            return nn.functional.linear(x, self.weight_q, self.bias)
        if self.cfg.act_mode == "none":
            # weight rounding alone: separates what the weights change from what the
            # per-token activation rounding changes
            return nn.functional.linear(x, self.weight_q, self.bias)
        if self.cfg.act_mode == "dynamic":
            # per-token scale, detached so the straight-through estimator sees the
            # rounding only; this is the form deployment stacks use
            s = (x.detach().abs().amax(dim=-1, keepdim=True) / self.cfg.a_qmax
                 ).clamp_min(1e-12)
            x = _fake_quant(x, s, self.cfg.a_qmax)
        elif float(self.act_scale) > 0:
            x = _fake_quant(x, self.act_scale.to(x.dtype), self.cfg.a_qmax)
        return nn.functional.linear(x, self.weight_q, self.bias)

    def finish_calibration(self):
        if self.cfg.act_mode == "dynamic" or self._calls == 0:
            return False
        self.act_scale.copy_((self.act_stat.clamp_min(1e-12) / self.cfg.a_qmax))
        return True


def _targeted(name: str, component: str) -> bool:
    is_vision = bool(VISION_PAT.search(name))
    if name.endswith("lm_head") or "lm_head." in name:
        return False
    if component == "both":
        return True
    return is_vision if component == "vis" else not is_vision


def wrap_model(model, cfg: W8A8Config) -> dict:
    """Replace the targeted Linear layers in place; returns a summary."""
    replaced, skipped = 0, 0
    for name, mod in list(model.named_modules()):
        for child_name, child in list(mod.named_children()):
            full = f"{name}.{child_name}" if name else child_name
            if not isinstance(child, nn.Linear):
                continue
            if not _targeted(full, cfg.component):
                skipped += 1
                continue
            setattr(mod, child_name, QuantLinear(child, cfg))
            # the module list above still references the replaced Linear, so its
            # weight would stay resident beside weight_q: two copies of the decoder
            # do not fit a 16 GB card. Dropping the reference changes no number.
            child._parameters["weight"] = None
            replaced += 1
    return dict(replaced=replaced, skipped=skipped, component=cfg.component,
                weight_bits=cfg.weight_bits, act_bits=cfg.act_bits,
                act_mode=cfg.act_mode,
                act_percentile=(cfg.act_percentile if cfg.act_mode == "static" else None))


def set_calibrating(model, on: bool):
    n = 0
    for mod in model.modules():
        if isinstance(mod, QuantLinear):
            mod.calibrating = on
            n += 1
    return n


def finish_calibration(model) -> dict:
    """Turn each layer's accumulated statistic into its activation scale."""
    done, scales = 0, []
    for mod in model.modules():
        if isinstance(mod, QuantLinear):
            if mod.finish_calibration():
                done += 1
                scales.append(float(mod.act_scale))
    scales.sort()
    return dict(layers_calibrated=done,
                act_scale_min=scales[0] if scales else None,
                act_scale_median=scales[len(scales) // 2] if scales else None,
                act_scale_max=scales[-1] if scales else None)


def save_scales(model, path: str):
    out = {n: float(m.act_scale) for n, m in model.named_modules()
           if isinstance(m, QuantLinear)}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(out, indent=1), encoding="utf-8")
    return len(out)


def load_scales(model, path: str) -> int:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    n = 0
    for name, mod in model.named_modules():
        if isinstance(mod, QuantLinear) and name in data:
            mod.act_scale.copy_(torch.tensor(float(data[name])))
            n += 1
    return n
