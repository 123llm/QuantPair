"""The transfer arm: perturbations built from an ensemble of public image-text
encoders, with no access to the victim at all.

This is the arm that matters most for the paper's claim. The white-box arms use
the released model as a surrogate, so a gap between builds can always be read as
surrogate mismatch. A perturbation built from CLIP encoders never sees any build,
so whatever gap it shows cannot come from matching one build's weights.

Method and hyper-parameters are M-Attack's published defaults, read off its own
default configuration rather than its README (the README's crop scale and step
size are overrides used to reproduce one table; see literature/s2_tools/
notes_tools.md section 5):

  surrogates    CLIP ViT-B/16 and ViT-B/32, ensembled, features L2-normalised
  epsilon       16/255          (optim.epsilon: 16)
  steps         300             (optim.steps: 300)
  step size     1/255           (optim.alpha: 1.0)
  crop scale    [0.5, 0.9] of the area, on BOTH the source and the target
  input         resized to 224 inside each extractor, bicubic, antialiased

Two departures, both recorded in docs/protocol.md rather than silently taken:

  * the published default ensemble's third member, LAION ViT-G/14, is about 5 GB
    and is not reachable from this network, so this arm runs on two of the three
    default surrogates. The reproduction type is "M-Attack (two of three default
    surrogates)" wherever it appears. Passing --surrogates b16,b32,l14 adds the
    locally available ViT-L/14 as a substitute, which is reported separately as a
    substitution, never as the default configuration.
  * the perturbation is optimised on the processor-resized 8-bit image, the same
    place the white-box arms put it, so that one budget definition holds across
    the paper and the measured L-infinity at the victim's input is exact. This is
    an interface choice, not a change to a published hyper-parameter: each
    extractor resizes its input to 224 regardless, so the method is untouched.

Each source image is paired with a fixed target image from the calibration split,
which the main split never contains, so the targets cannot leak main-split labels.

Usage:
  python transfer_mattack.py --model <victim dir, for its processor only> \
      --manifest main.jsonl --targets calib.jsonl --out_dir <dir> [--limit 8]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "scripts"))
from paths import image_path  # noqa: E402
from patchify import (PatchLayout, pixel_values_to_image,  # noqa: E402
                      verify_round_trip)

# the default configuration's own values
EPS_DEFAULT = 16.0
STEPS_DEFAULT = 300
ALPHA_DEFAULT = 1.0
CROP_SCALE = (0.5, 0.9)
INPUT_RES = 224

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

# The surrogate checkpoints sit in different places on the workstation and on the
# cluster, so the directory holding them is configurable and the names are fixed.
_SURROGATE_DIR = os.environ.get("QUANTPAIR_SURROGATE_DIR",
                                "/opt/quantpair/models")
MODELS = {"b16": f"{_SURROGATE_DIR}/openai__clip-vit-base-patch16",
          "b32": f"{_SURROGATE_DIR}/openai__clip-vit-base-patch32",
          "l14": f"{_SURROGATE_DIR}/openai__clip-vit-large-patch14"}


class Ensemble:
    """The surrogate ensemble. Inputs are [0,1] float tensors, C x H x W."""

    def __init__(self, names: list[str], device: str):
        from transformers import CLIPModel
        self.names, self.models = names, []
        for n in names:
            m = CLIPModel.from_pretrained(MODELS[n]).to(device).eval()
            for p in m.parameters():
                p.requires_grad_(False)
            self.models.append(m)
        self.device = device
        self.mean = torch.tensor(CLIP_MEAN, device=device).view(3, 1, 1)
        self.std = torch.tensor(CLIP_STD, device=device).view(3, 1, 1)

    @staticmethod
    def _tensor(f):
        """Depending on the version this returns the model output object rather
        than the pooled features, so unwrap it instead of assuming."""
        if isinstance(f, torch.Tensor):
            return f
        for attr in ("image_embeds", "pooler_output", "last_hidden_state"):
            cand = getattr(f, attr, None)
            if isinstance(cand, torch.Tensor):
                return cand if cand.dim() == 2 else cand.mean(1)
        raise TypeError(f"cannot read features out of {type(f).__name__}")

    def features(self, crop: torch.Tensor) -> list:
        """One L2-normalised feature vector per surrogate, gradients intact."""
        x = ((crop - self.mean) / self.std).unsqueeze(0)
        out = []
        for m in self.models:
            f = self._tensor(m.get_image_features(pixel_values=x))
            out.append(torch.nn.functional.normalize(f.float(), dim=-1))
        return out


def random_resized_crop(x: torch.Tensor, gen: torch.Generator,
                        scale=CROP_SCALE, res=INPUT_RES) -> torch.Tensor:
    """Crop a random area fraction with a random aspect ratio, then resize.

    The semantics of torchvision's RandomResizedCrop, written out so the sampling
    is seeded by our own generator and the resize stays differentiable.
    """
    _, H, W = x.shape
    area = H * W
    for _ in range(10):
        target = area * (scale[0] + (scale[1] - scale[0]) *
                         float(torch.rand(1, generator=gen)))
        logr = torch.empty(1).uniform_(float(torch.log(torch.tensor(3 / 4))),
                                       float(torch.log(torch.tensor(4 / 3))),
                                       generator=gen)
        ar = float(torch.exp(logr))
        w = int(round((target * ar) ** 0.5))
        h = int(round((target / ar) ** 0.5))
        if 0 < w <= W and 0 < h <= H:
            i = int(torch.randint(0, H - h + 1, (1,), generator=gen))
            j = int(torch.randint(0, W - w + 1, (1,), generator=gen))
            crop = x[:, i:i + h, j:j + w]
            break
    else:
        crop = x
    return torch.nn.functional.interpolate(
        crop.unsqueeze(0), size=(res, res), mode="bicubic",
        align_corners=False, antialias=True).squeeze(0).clamp(0, 1)


def resized_8bit(processor, img, device):
    """The victim's own preprocessing, inverted back to an 8-bit image."""
    inputs = processor(text=["x"], images=[img], return_tensors="pt")
    pv = inputs["pixel_values"].to(device).float()
    L = PatchLayout(processor, inputs["image_grid_thw"].cpu())
    ok, det = verify_round_trip(pv.cpu(), L)
    if not ok:
        raise SystemExit(f"patch layout round trip failed: {det}")
    return (pixel_values_to_image(pv, L).clamp(0, 1) * 255).round()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="victim dir; only its processor is used")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--targets", required=True, help="manifest the target images come from")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--surrogates", default="b16,b32")
    ap.add_argument("--eps", type=float, default=EPS_DEFAULT)
    ap.add_argument("--steps", type=int, default=STEPS_DEFAULT)
    ap.add_argument("--alpha", type=float, default=ALPHA_DEFAULT)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()

    names = [s.strip() for s in a.surrogates.split(",") if s.strip()]
    kind = ("two of three default surrogates" if names == ["b16", "b32"]
            else f"substituted ensemble ({'+'.join(names)})")
    eps, E = a.eps / 255.0, round(a.eps)
    out_dir = Path(a.out_dir)
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    (out_dir / "clean").mkdir(parents=True, exist_ok=True)

    from PIL import Image
    from transformers import AutoProcessor
    processor = AutoProcessor.from_pretrained(a.model)
    ens = Ensemble(names, a.device)
    tag = a.tag or f"mattack-{'+'.join(names)}-eps{a.eps:g}"
    print(f"transfer arm: M-Attack, {kind}")
    print(f"  surrogates={names} eps={a.eps}/255 steps={a.steps} alpha={a.alpha}/255 "
          f"crop_scale={CROP_SCALE}")

    items = [json.loads(l) for l in Path(a.manifest).read_text(encoding="utf-8").splitlines()
             if l.strip()]
    tgts = [json.loads(l) for l in Path(a.targets).read_text(encoding="utf-8").splitlines()
            if l.strip()]
    if a.limit:
        items = items[: a.limit]

    recs, man_adv, man_clean = [], [], []
    t0 = time.time()
    for i, it in enumerate(items):
        gen = torch.Generator().manual_seed(a.seed * 100003 + i)
        tgt = tgts[i % len(tgts)]
        base8 = resized_8bit(processor, Image.open(image_path(it["image"])).convert("RGB"), a.device)
        t8 = resized_8bit(processor, Image.open(image_path(tgt["image"])).convert("RGB"), a.device)
        x0, xt = base8 / 255.0, t8 / 255.0

        clean_png = out_dir / "clean" / f"{it['item_id']}.png"
        Image.fromarray(base8.to(torch.uint8).permute(1, 2, 0).cpu().numpy()).save(
            clean_png, format="PNG", optimize=True)

        delta = torch.zeros_like(x0, requires_grad=True)
        first = last = None
        for step in range(a.steps):
            adv = (x0 + delta).clamp(0, 1)
            fa = ens.features(random_resized_crop(adv, gen))
            with torch.no_grad():
                ft = ens.features(random_resized_crop(xt, gen))
            sim = sum((p * q).sum() for p, q in zip(fa, ft)) / len(fa)
            g, = torch.autograd.grad(sim, delta)
            with torch.no_grad():
                delta += (a.alpha / 255.0) * g.sign()     # ascend the similarity
                delta.clamp_(-eps, eps)
                delta.copy_(((x0 + delta).clamp(0, 1) - x0))
            v = float(sim.detach())
            first = v if first is None else first
            last = v

        adv8 = ((x0 + delta).detach().clamp(0, 1) * 255).round().clamp(
            base8 - E, base8 + E).clamp(0, 255)
        png = out_dir / "images" / f"{it['item_id']}.png"
        Image.fromarray(adv8.to(torch.uint8).permute(1, 2, 0).cpu().numpy()).save(
            png, format="PNG", optimize=True)
        recs.append(dict(item_id=it["item_id"], build="none (victim not used)",
                         attack=f"M-Attack ({kind}), faithful reimplementation",
                         surrogates=names, eps_255=a.eps, steps=a.steps,
                         alpha_255=a.alpha, crop_scale=list(CROP_SCALE),
                         target_item=tgt["item_id"],
                         sim_first=round(first, 4), sim_last=round(last, 4),
                         linf_measured_255=float((adv8 - base8).abs().max().cpu()),
                         png_sha256=hashlib.sha256(png.read_bytes()).hexdigest()))
        row = dict(it, target=None, original_image=it["image"],
                   clean_resized_image=str(clean_png), mattack_target=tgt["item_id"])
        man_adv.append(dict(row, image=str(png)))
        man_clean.append(dict(row, image=str(clean_png)))
        print(f"  {i+1}/{len(items)}  {(time.time()-t0)/(i+1):.1f}s/image  "
              f"cos {first:.3f}->{last:.3f}  target={tgt['item_id']}", flush=True)

    for name, rows in (("attack_log.jsonl", recs), ("manifest_adv.jsonl", man_adv),
                       ("manifest_clean.jsonl", man_clean)):
        (out_dir / name).write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    print(f"\nwrote {len(recs)} images to {out_dir} (tag {tag})")
    print(f"  max measured linf {max(r['linf_measured_255'] for r in recs):.1f}/255 "
          f"(budget {a.eps}/255)")
    print(f"  mean cosine {sum(r['sim_first'] for r in recs)/len(recs):.3f} -> "
          f"{sum(r['sim_last'] for r in recs)/len(recs):.3f}")
    print(f"  {time.time()-t0:.0f}s total, {(time.time()-t0)/len(recs):.1f}s/image")


if __name__ == "__main__":
    main()
