"""Gradient-free attack, for the one build where gradients can be unreliable.

Only the activation-quantised build rounds its activations, so only there can the
straight-through gradient be a poor guide. The weight-only builds dequantise to
dense floats and their input gradients are exact (docs/feasibility.md item 13), so
running a query-based attack on them would be testing nothing. This script is the
control for H2d: if a gradient-free search beats the gradient attack on the
activation-quantised build, the gradient there is misleading.

The search is the published random-search scheme of Andriushchenko et al. (ECCV
2020): propose a square patch of the image set to the corners of the budget ball,
accept the proposal when the objective improves, shrink the patch over the
schedule. Hyper-parameters are that paper's defaults (p_init = 0.05 and its halving
schedule); reproduction type is a faithful reimplementation, not the authors' code,
and the paper is cited as such.

The search objective is that paper's margin, not cross-entropy: for the untargeted
goal, the first answer token's logit minus the best competing logit, driven down
until it crosses zero and the greedy answer changes. This matters here rather than
being a detail. The correct answer's negative log-likelihood rounds to exactly 0.0
in float32 on most items of this task, because -log(p) is unresolvable once p is
within 6e-8 of 1. The gradient attack does not care -- its step is sign(grad),
which ignores the gradient's magnitude -- but a search that compares objective
values accepts nothing from a flat 0.0, and would report no effect for reasons
having nothing to do with the build. The margin is resolved everywhere. The clean
negative log-likelihood is recorded on every item anyway, so this arm and the
gradient arm stay readable against each other.

The budget is the same pixel-space L-infinity ball as the gradient attack, and the
result goes through the same 8-bit file round trip, so the two are comparable.

Usage:
  python square.py --model <dir> --manifest in.jsonl --out_dir <dir> \
      --build w8a8 --queries 2000 [--eps 4] [--limit 10]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "builds"))
from attack import (TARGETS, answer_nll, build_sequence, load,  # noqa: E402
                    question_text)
sys.path.insert(0, str(HERE.parent / "scripts"))
from paths import image_path  # noqa: E402
from patchify import (PatchLayout, image_to_pixel_values,  # noqa: E402
                      pixel_values_to_image, verify_round_trip)

P_INIT = 0.05            # the paper's default fraction of pixels per proposal
# the same threshold attack.py uses, and for the same reason (decisions.md 38):
# an untargeted objective whose clean loss is below floating-point resolution
# carries no signal, and random search is hit harder than the gradient attack --
# it accepts only a strict improvement, so from a flat 0.0 it accepts nothing.
DEGENERATE_LOSS = 1e-6


def p_schedule(it: int, n_iters: int, p_init: float = P_INIT) -> float:
    """The published halving schedule, expressed as a fraction of the iterations."""
    frac = it / n_iters
    for bound, div in ((0.001, 1), (0.02, 2), (0.05, 4), (0.1, 8), (0.2, 16),
                       (0.4, 32), (0.6, 64), (0.8, 128), (0.9, 256)):
        if frac <= bound:
            return p_init / div
    return p_init / 512


@torch.no_grad()
def loss_of(model, inputs, x, L, run_dtype, prompt_len):
    pv = image_to_pixel_values(x.clamp(0, 1), L).to(run_dtype)
    return float(answer_nll(model, inputs, pv, prompt_len).detach())


@torch.no_grad()
def margin_of(model, inputs, x, L, run_dtype, prompt_len):
    """The published search objective: the first answer token's logit minus the
    best competing one. Positive means the greedy answer is still the scored one;
    crossing zero is the untargeted attack succeeding. Read at prompt_len - 1,
    the position whose prediction is the first answer token, and in float32."""
    pv = image_to_pixel_values(x.clamp(0, 1), L).to(run_dtype)
    kw = {k: v for k, v in inputs.items() if k != "pixel_values"}
    logits = model(pixel_values=pv, **kw).logits[0, prompt_len - 1].float()
    y = int(inputs["input_ids"][0, prompt_len])
    true = logits[y].clone()
    logits[y] = float("-inf")
    return float(true - logits.max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--build", default="w8a8",
                    choices=["released", "nf4", "compressed", "control", "w8a8"])
    ap.add_argument("--component", default="both", choices=["both", "lm", "vis", "none"])
    ap.add_argument("--reference", default="")
    ap.add_argument("--residual", default="")
    ap.add_argument("--control", default="")
    ap.add_argument("--act_mode", default="dynamic", choices=["dynamic", "static"])
    ap.add_argument("--act_scales", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--objective", default="untargeted", choices=["untargeted", "targeted"])
    ap.add_argument("--attack_dtype", default="released", choices=["released", "fp32"])
    ap.add_argument("--eps", type=float, default=4.0)
    ap.add_argument("--queries", type=int, default=2000)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()

    eps = a.eps / 255.0
    E = round(eps * 255)
    out_dir = Path(a.out_dir)
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    (out_dir / "clean").mkdir(parents=True, exist_ok=True)

    from PIL import Image
    from transformers import AutoProcessor
    processor = AutoProcessor.from_pretrained(a.model)
    model, released, run_dtype, info = load(a)
    tag = a.tag or f"square-{a.build}-{a.objective}"
    print(f"gradient-free attack build={tag} info={str(info)[:140]}")
    print(f"  objective={a.objective} eps={a.eps}/255 queries={a.queries}")

    items = [json.loads(l) for l in Path(a.manifest).read_text(encoding="utf-8").splitlines()
             if l.strip()]
    if a.limit:
        items = items[: a.limit]

    recs, man_adv, man_clean = [], [], []
    t0 = time.time()
    for i, it in enumerate(items):
        gen = torch.Generator(device="cpu").manual_seed(a.seed * 100003 + i)
        img = Image.open(image_path(it["image"])).convert("RGB")
        question = question_text(it)
        if a.objective == "targeted":
            answer_text = target = TARGETS[i % len(TARGETS)]
            # the target sentence's negative log-likelihood, driven down; it starts
            # around 7 nats, so there is no resolution problem to work around here
            score_of = loss_of
            better = lambda new, cur: new < cur
        else:
            answer_text, target = it["answer"].strip().upper(), None
            # the published margin, driven down until the greedy answer changes
            score_of = margin_of
            better = lambda new, cur: new < cur
        inputs, prompt_len = build_sequence(processor, img, question, answer_text)
        inputs = {k: (v.to(a.device) if hasattr(v, "to") else v) for k, v in inputs.items()}
        pv0 = inputs.pop("pixel_values").to(run_dtype)
        L = PatchLayout(processor, inputs["image_grid_thw"].cpu())
        ok, det = verify_round_trip(pv0.float().cpu(), L)
        if not ok:
            raise SystemExit(f"patch layout round trip failed on {it['item_id']}: {det}")

        base8 = (pixel_values_to_image(pv0.float(), L).clamp(0, 1) * 255).round()
        x0 = base8 / 255.0
        clean_png = out_dir / "clean" / f"{it['item_id']}.png"
        Image.fromarray(base8.to(torch.uint8).permute(1, 2, 0).cpu().numpy()).save(
            clean_png, format="PNG", optimize=True)

        C, H, W = x0.shape
        # the clean image first: it is the baseline the degenerate-objective flag
        # is read off, and attack.py's loss_first means the same thing
        clean_loss = loss_of(model, inputs, x0, L, run_dtype, prompt_len)
        clean_score = score_of(model, inputs, x0, L, run_dtype, prompt_len)
        # the published initialisation: vertical stripes at the corners of the ball
        stripes = (torch.randint(0, 2, (C, 1, W), generator=gen).to(x0.device) * 2 - 1)
        x = (x0 + eps * stripes.expand(C, H, W)).clamp(0, 1)
        cur = score_of(model, inputs, x, L, run_dtype, prompt_len)
        loss0, used = cur, 3

        while used < a.queries:
            p = p_schedule(used, a.queries)
            s = max(1, int(round(math.sqrt(p * H * W))))
            s = min(s, H, W)
            r = int(torch.randint(0, H - s + 1, (1,), generator=gen))
            c = int(torch.randint(0, W - s + 1, (1,), generator=gen))
            cand = x.clone()
            sign = (torch.randint(0, 2, (C, 1, 1), generator=gen).to(x0.device) * 2 - 1)
            patch = x0[:, r:r + s, c:c + s] + eps * sign
            cand[:, r:r + s, c:c + s] = patch.clamp(0, 1)
            new = score_of(model, inputs, cand, L, run_dtype, prompt_len)
            used += 1
            if better(new, cur):
                x, cur = cand, new

        adv8 = (x.clamp(0, 1) * 255).round().clamp(base8 - E, base8 + E).clamp(0, 255)
        png = out_dir / "images" / f"{it['item_id']}.png"
        Image.fromarray(adv8.to(torch.uint8).permute(1, 2, 0).cpu().numpy()).save(
            png, format="PNG", optimize=True)
        recs.append(dict(item_id=it["item_id"], build=tag, objective=a.objective,
                         attack="square random search (faithful reimplementation)",
                         eps_255=a.eps, queries=used, target=target,
                         answer_scored=answer_text,
                         search_objective=("first-token margin"
                                           if a.objective == "untargeted"
                                           else "target-sentence nll"),
                         score_clean=round(clean_score, 4),
                         score_after_init=round(loss0, 4),
                         score_last=round(cur, 4),
                         # the gradient arm's loss, on the clean image, kept so the
                         # two arms can be read against each other
                         loss_first=round(clean_loss, 4),
                         loss_first_exact=float(clean_loss),
                         nll_unresolved=bool(a.objective == "untargeted"
                                             and clean_loss < DEGENERATE_LOSS),
                         # the search's own signal; this is what would make the arm
                         # unable to say anything, and the margin is why it does not
                         objective_degenerate=bool(abs(clean_score)
                                                   < DEGENERATE_LOSS),
                         linf_measured_255=float((adv8 - base8).abs().max().cpu()),
                         pixels_changed_frac=round(float((adv8 != base8).float().mean().cpu()), 4),
                         png_sha256=hashlib.sha256(png.read_bytes()).hexdigest()))
        row = dict(it, target=target, original_image=it["image"],
                   clean_resized_image=str(clean_png))
        man_adv.append(dict(row, image=str(png)))
        man_clean.append(dict(row, image=str(clean_png)))
        print(f"  {i+1}/{len(items)}  {(time.time()-t0)/(i+1):.1f}s/image  "
              f"score {clean_score:.3f}->{cur:.3f}  queries={used}")

    for name, rows in (("attack_log.jsonl", recs), ("manifest_adv.jsonl", man_adv),
                       ("manifest_clean.jsonl", man_clean)):
        (out_dir / name).write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    print(f"\nwrote {len(recs)} images to {out_dir}")
    nd = sum(r["objective_degenerate"] for r in recs)
    if nd:
        print(f"  search objective carried no signal on {nd}/{len(recs)} items "
              f"(|clean score| < {DEGENERATE_LOSS:g}); reported separately, "
              f"not counted as resistance")
    nu = sum(r["nll_unresolved"] for r in recs)
    if nu:
        print(f"  for reference, the gradient arm's loss is unresolved on "
              f"{nu}/{len(recs)} of these items, which is why this arm searches "
              f"on the published margin instead")
    sc = [r["score_clean"] for r in recs]
    print(f"  clean score {min(sc):.2f} to {max(sc):.2f}, "
          f"mean {sum(sc)/len(sc):.2f} -> {sum(r['score_last'] for r in recs)/len(recs):.2f}")
    flipped = sum(r["score_last"] < 0 for r in recs)
    print(f"  search drove the margin below zero on {flipped}/{len(recs)} items")
    print(f"  max measured linf {max(r['linf_measured_255'] for r in recs):.1f}/255 "
          f"(budget {a.eps}/255)")
    print(f"  {time.time()-t0:.0f}s total, {(time.time()-t0)/len(recs):.1f}s/image")


if __name__ == "__main__":
    main()
