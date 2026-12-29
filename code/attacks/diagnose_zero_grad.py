"""Why the untargeted attack makes no progress on a few items.

Three of forty items kept the correct answer at both 1/255 and 2/255, and the
same three at both budgets, with the loss unchanged from the first step. That
pattern is an implementation problem, not robustness: a genuinely hard item would
still move its loss. This script decides between the candidate causes by
measuring them, for the named items and for a control item that the attack did
flip:

  the loss value itself              -- is the negative log-likelihood underflowing
  the gradient at the pixels         -- is it exactly zero, so sign() takes no step
  the same with float32 logits       -- does an upcast loss restore the gradient
  the logit margin over the runners-up

Usage:
  python diagnose_zero_grad.py --model <dir> --manifest <probe manifest> \
      --items nips2017_0703,nips2017_0726,nips2017_0969 --control nips2017_0701
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "builds"))
from attack import build_sequence, load, question_text  # noqa: E402
from patchify import PatchLayout, image_to_pixel_values, pixel_values_to_image  # noqa: E402


def nll_from_logits(logits, labels, upcast: bool):
    """The same quantity the model's own loss computes, with the precision of the
    log-softmax under our control."""
    lg = logits[:, :-1]
    tg = labels[:, 1:]
    if upcast:
        lg = lg.float()
    lp = torch.log_softmax(lg, dim=-1)
    keep = tg != -100
    idx = tg.clamp_min(0).unsqueeze(-1)
    tok = lp.gather(-1, idx).squeeze(-1)
    return -(tok * keep).sum() / keep.sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--control", default="")
    ap.add_argument("--build", default="released")
    ap.add_argument("--component", default="none")
    ap.add_argument("--reference", default="")
    ap.add_argument("--residual", default="")
    ap.add_argument("--act_mode", default="dynamic")
    ap.add_argument("--act_scales", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--attack_dtype", default="released", choices=["released", "fp32"])
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    from PIL import Image
    from transformers import AutoProcessor
    processor = AutoProcessor.from_pretrained(a.model)

    class _A:                       # load() reads these attribute names
        pass
    la = _A()
    for k in ("model", "build", "component", "reference", "residual", "act_mode",
              "act_scales", "seed", "attack_dtype", "device"):
        setattr(la, k, getattr(a, k))
    la.control = ""
    model, released, run_dtype, info = load(la)
    print(f"build={a.build} run_dtype={run_dtype} info={str(info)[:100]}")

    items = {json.loads(l)["item_id"]: json.loads(l)
             for l in Path(a.manifest).read_text(encoding="utf-8").splitlines() if l.strip()}
    want = [s for s in a.items.split(",") if s] + ([a.control] if a.control else [])

    print(f"\n{'item':<16}{'role':<9}{'loss(run)':>12}{'loss(fp32)':>12}"
          f"{'|grad| run':>13}{'|grad| fp32':>13}{'margin':>9}")
    for iid in want:
        it = items[iid]
        role = "control" if iid == a.control else "stuck"
        img = Image.open(it["image"]).convert("RGB")
        inputs, prompt_len = build_sequence(processor, img, question_text(it),
                                            it["answer"].strip().upper())
        inputs = {k: (v.to(a.device) if hasattr(v, "to") else v) for k, v in inputs.items()}
        pv0 = inputs.pop("pixel_values").to(run_dtype)
        L = PatchLayout(processor, inputs["image_grid_thw"].cpu())
        base = pixel_values_to_image(pv0.float(), L).clamp(0, 1)

        labels = inputs["input_ids"].clone()
        labels[:, :prompt_len] = -100
        kw = {k: v for k, v in inputs.items() if k != "pixel_values"}

        out = []
        for upcast in (False, True):
            x = base.clone().requires_grad_(True)
            pv = image_to_pixel_values(x, L).to(run_dtype)
            logits = model(pixel_values=pv, **kw).logits
            loss = nll_from_logits(logits, labels, upcast)
            g, = torch.autograd.grad(loss, x)
            out.append((float(loss.detach()), float(g.abs().max()),
                        int((g != 0).sum())))
        with torch.no_grad():
            lg = model(pixel_values=image_to_pixel_values(base, L).to(run_dtype),
                       **kw).logits[0, -1].float()
            top = lg.topk(2).values
            margin = float(top[0] - top[1])
        print(f"{iid:<16}{role:<9}{out[0][0]:>12.3e}{out[1][0]:>12.3e}"
              f"{out[0][1]:>13.3e}{out[1][1]:>13.3e}{margin:>9.2f}")
        print(f"{'':<25}nonzero gradient entries: run {out[0][2]}, fp32 {out[1][2]}"
              f" of {base.numel()}")


if __name__ == "__main__":
    main()
