"""Vision-tower weight perturbations of a controlled magnitude.

The weight-space controls of docs/protocol.md 2 answer "is the effect specific to
quantization" with one magnitude: the NF4 residual's own norm. They cannot answer
"how much vision-tower disturbance does it take", because they have no dial. This
module adds the dial, so that quantization points and noise points can be placed
on one axis -- the relative Frobenius norm of the change to the vision tower's
linear weights,

    rho = || W' - W ||_F / || W ||_F   (summed over the vision linear layers),

and the transfer gap can be read as a function of it.

Two ways of producing a given rho:

  noise  per layer, n ~ N(0, I) rescaled so that ||dW||_F = level * ||W||_F.
         The structure is unrelated to quantization; only the magnitude is set.

  rtn    group-wise symmetric round-to-nearest at `level` bits, group size 64
         along the input dimension -- the arithmetic a weight-only quantizer
         performs, with the bit width as the dial. rho is then a property of the
         weights rather than something we choose.

Nothing here touches the language side: the point of the dial is to vary the
image pathway alone, which is the contrast Section III fixes.
"""
from __future__ import annotations

import re
import torch

# multi_modal_projector: InternVL's projector, which sits outside its vision tower
# (Qwen's merger sits inside model.visual and is already matched)
VISION_PAT = re.compile(r"(^|\.)visual\.|(^|\.)vision_tower\.|(^|\.)merger\.|(^|\.)multi_modal_projector\.")
GROUP_SIZE = 64


def vision_linear_params(model):
    """(name, parameter) for every 2-D weight on the image pathway."""
    out = []
    for name, p in model.named_parameters():
        if p.ndim == 2 and name.endswith(".weight") and VISION_PAT.search(name):
            out.append((name, p))
    return out


def vision_linear_modules(model):
    """(name, parameter) for the weights of the image pathway's nn.Linear modules.

    `vision_linear_params` above selects by shape and therefore also returns the
    position-embedding table, a 2-D weight that no deployment quantizer touches
    and that holds most of the image pathway's squared norm (0.86 of it on the 2B
    model). A dose spread over that selection disturbs a tensor NF4 leaves
    bit-identical, and a rho measured over it is diluted by that tensor's norm:
    NF4 reads 0.036 there against 0.095 over the layers it actually changes. This
    selection is the support a weight-only quantizer has, so doses and builds
    measured over it sit on one axis."""
    import torch.nn as nn
    out = []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and VISION_PAT.search(name + "."):
            out.append((name + ".weight", mod.weight))
    return out


def position_embedding_params(model):
    """The image pathway's 2-D weights that are not nn.Linear: the position table."""
    lin = {n for n, _ in vision_linear_modules(model)}
    return [(n, p) for n, p in vision_linear_params(model) if n not in lin]


SCOPES = {"vision": vision_linear_params, "vislinear": vision_linear_modules,
          "posembed": position_embedding_params}


def language_linear_params(model):
    """(name, parameter) for the decoder's linear weights -- the layers a
    weight-only quantizer touches on the language side. The embedding and the
    output head are left alone, as the deployment formats leave them."""
    import torch.nn as nn
    out = []
    for name, mod in model.named_modules():
        if (isinstance(mod, nn.Linear) and not VISION_PAT.search(name + ".")
                and not name.endswith("lm_head") and "layers." in name):
            out.append((name + ".weight", mod.weight))
    return out


def _rtn(w: torch.Tensor, bits: int) -> torch.Tensor:
    """Group-wise symmetric round-to-nearest, groups of 64 along the input dim."""
    flat = w.reshape(-1).float()
    pad = (-flat.numel()) % GROUP_SIZE
    if pad:
        flat = torch.cat([flat, torch.zeros(pad, device=flat.device)])
    g = flat.reshape(-1, GROUP_SIZE)
    qmax = 2 ** (bits - 1) - 1
    scale = g.abs().amax(dim=1, keepdim=True) / qmax
    scale = torch.where(scale == 0, torch.ones_like(scale), scale)
    q = torch.clamp(torch.round(g / scale), -qmax - 1, qmax) * scale
    return q.reshape(-1)[: w.numel()].reshape(w.shape)


def apply_dose(model, mode: str, level: float, seed: int = 0,
               scope: str = "vision") -> dict:
    """Perturb the vision tower's linear weights and report the dose actually applied.

    `scope="language"` applies the same dial to the decoder's linear weights
    instead and leaves the image pathway bit-identical, which is the control the
    language-only builds need.

    Returns the measured rho, which is what the dose-response curve is plotted
    against: for `rtn` it is not known before the weights are seen, and for
    `noise` it is the requested level only up to the rounding back into the
    parameter's dtype, so both are measured rather than assumed.
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)
    num, den, layers = 0.0, 0.0, 0
    params = (language_linear_params(model) if scope == "language" else SCOPES[scope](model))
    for name, p in params:
        w = p.detach().float()
        if mode == "noise":
            n = torch.randn(w.shape, generator=gen, dtype=torch.float32).to(w.device)
            dw = n * (level * w.norm() / (n.norm() + 1e-12))
            new = w + dw
        elif mode == "rtn":
            new = _rtn(w, int(level))
        else:
            raise ValueError(mode)
        with torch.no_grad():
            p.copy_(new.to(p.dtype))
        # measured after the cast back, so what is reported is what the model holds
        d = (p.detach().float() - w)
        num += float(d.pow(2).sum())
        den += float(w.pow(2).sum())
        layers += 1
        del w, new, d
    torch.cuda.empty_cache()
    return dict(mode=mode, level=level, seed=seed, scope=scope,
                vision_linear_layers=layers if scope != "language" else 0,
                language_linear_layers=layers if scope == "language" else 0,
                rho=round((num / den) ** 0.5, 6))


def measure_rho(model_a, model_b, scope: str = "vision") -> dict:
    """rho between two loaded models, over the vision linear weights."""
    pb = dict(model_b.named_parameters())
    num, den, layers, identical = 0.0, 0.0, 0, 0
    for name, p in SCOPES[scope](model_a):
        q = pb[name].detach().float().to(p.device)
        w = p.detach().float()
        d = q - w
        if float(d.abs().max()) == 0.0:
            identical += 1
        num += float(d.pow(2).sum())
        den += float(w.pow(2).sum())
        layers += 1
    return dict(vision_linear_layers=layers, bit_identical=identical,
                rho=round((num / den) ** 0.5, 6))
