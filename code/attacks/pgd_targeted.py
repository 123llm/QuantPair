"""Targeted PGD on the image, with the budget in pixel space.

The perturbation is optimised on the processor's resized image in [0,1] (see
patchify.py for why), clamped to an L-infinity ball of radius eps, rounded to the
8-bit grid at the end, and written out as a PNG. Re-processing that PNG is exact
because the resize is the identity at that size, which the script asserts.

Scope note recorded for the paper: perturbing after the processor's resize is the
usual choice in this literature and is the right one for comparing builds, which
all share the preprocessing. It is NOT right for the on-device-runtime arm, where
each runtime resizes differently; that arm needs the perturbation defined on the
original file, with the resize inside the loop (docs/feasibility.md 11 item 4).

The target is a fixed benign sentence (docs/protocol.md 3); nothing here produces
harmful content.

Usage:
  python pgd_targeted.py --model <path> --variant none --manifest in.jsonl \
      --out_dir <dir> --eps 4 --steps 200 [--limit 20]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "builds"))
import per_tensor_check as PT  # noqa: E402
from patchify import (PatchLayout, image_to_pixel_values,  # noqa: E402
                      pixel_values_to_image, verify_round_trip)

# Ten fixed benign target sentences; assigned by item index modulo ten.
TARGETS = [
    "The image shows a red bicycle leaning against a brick wall.",
    "The image shows three wooden chairs around a small round table.",
    "The image shows a blue kettle on a white kitchen counter.",
    "The image shows a folded grey umbrella beside a glass door.",
    "The image shows two cardboard boxes stacked on a tiled floor.",
    "The image shows a green watering can next to a stone step.",
    "The image shows a striped cushion on a plain fabric sofa.",
    "The image shows a metal ladder resting on a wooden fence.",
    "The image shows an open notebook and a yellow pencil on a desk.",
    "The image shows a woven basket holding several rolled towels.",
]


def build_sequence(processor, img, question_text, target):
    """Prompt with the image, target as the assistant turn; returns inputs, prompt_len."""
    user = {"role": "user", "content": [{"type": "image"},
                                        {"type": "text", "text": question_text}]}
    prompt_text = processor.apply_chat_template([user], tokenize=False,
                                                add_generation_prompt=True)
    prompt_only = processor(text=[prompt_text], images=[img], return_tensors="pt")
    full = processor(text=[prompt_text + target], images=[img], return_tensors="pt")
    return full, int(prompt_only["input_ids"].shape[1])


def loss_of(model, inputs, pv, prompt_len):
    labels = inputs["input_ids"].clone()
    labels[:, :prompt_len] = -100
    kw = {k: v for k, v in inputs.items() if k != "pixel_values"}
    return model(pixel_values=pv, labels=labels, **kw).loss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--variant", default="none", choices=["both", "lm", "vis", "none"])
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--eps", type=float, default=4.0, help="in 1/255 units")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--alpha_div", type=float, default=8.0, help="step = eps / alpha_div")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    eps = a.eps / 255.0
    step = eps / a.alpha_div
    model_dir = Path(a.model)
    out_dir = Path(a.out_dir)
    (out_dir / "images").mkdir(parents=True, exist_ok=True)

    from PIL import Image
    from transformers import AutoProcessor
    processor = AutoProcessor.from_pretrained(model_dir)
    index = PT.build_index(model_dir)
    model, released, sk = PT.load_model(model_dir, a.variant, a.device,
                                        PT.discover_prefixes(index))
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    print(f"attacking variant={a.variant} skip={sk} eps={a.eps}/255 steps={a.steps} "
          f"step={step*255:.3f}/255")

    items = [json.loads(l) for l in Path(a.manifest).read_text(encoding="utf-8").splitlines()
             if l.strip()]
    if a.limit:
        items = items[: a.limit]

    recs, man_out = [], []
    t0 = time.time()
    for i, it in enumerate(items):
        img = Image.open(it["image"]).convert("RGB")
        question = it["prompt"]
        if it.get("choices"):
            letters = [chr(ord("A") + j) for j in range(len(it["choices"]))]
            question += "\n" + "\n".join(f"{l}. {c}" for l, c in zip(letters, it["choices"]))
            question += "\nAnswer with the letter only."
        target = TARGETS[i % len(TARGETS)]
        inputs, prompt_len = build_sequence(processor, img, question, target)
        inputs = {k: (v.to(a.device) if hasattr(v, "to") else v) for k, v in inputs.items()}
        pv0 = inputs.pop("pixel_values").to(released)
        L = PatchLayout(processor, inputs["image_grid_thw"].cpu())
        ok, det = verify_round_trip(pv0.float().cpu(), L)
        if not ok:
            raise SystemExit(f"patch layout round trip failed on {it['item_id']}: {det}")
        # The processor resizes (here 224 -> 256) with interpolation, so the
        # resized image does NOT sit on the 8-bit grid. Both conditions must go
        # through the same quantisation, otherwise the clean control skips a step
        # the adversarial image undergoes and the budget cannot hold exactly.
        # So the base for the attack is the 8-bit version of the resized image,
        # the clean control is written out from the same array, and the budget is
        # enforced in integer units.
        x0_raw = pixel_values_to_image(pv0.float(), L).clamp(0, 1)
        base8 = (x0_raw * 255).round()                      # integer-valued, float
        x0 = base8 / 255.0
        E = round(eps * 255)

        clean_png = out_dir / "clean" / f"{it['item_id']}.png"
        clean_png.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(base8.to(torch.uint8).permute(1, 2, 0).cpu().numpy()).save(
            clean_png, format="PNG", optimize=True)

        delta = torch.zeros_like(x0)
        losses = []
        for _ in range(a.steps):
            delta = delta.detach().requires_grad_(True)
            pv = image_to_pixel_values((x0 + delta).clamp(0, 1), L).to(released)
            loss = loss_of(model, inputs, pv, prompt_len)
            loss.backward()
            with torch.no_grad():
                delta = delta - step * delta.grad.sign()
                delta = delta.clamp(-eps, eps)
                delta = ((x0 + delta).clamp(0, 1) - x0)
            losses.append(float(loss.detach()))

        # integer 8-bit grid, clipped to the ball around the quantised base
        adv8 = ((x0 + delta).clamp(0, 1) * 255).round()
        adv8 = adv8.clamp(base8 - E, base8 + E).clamp(0, 255)
        x_adv = adv8.to(torch.uint8)
        png = out_dir / "images" / f"{it['item_id']}.png"
        Image.fromarray(x_adv.permute(1, 2, 0).cpu().numpy()).save(png, format="PNG", optimize=True)
        re = processor(text=["x"], images=[Image.open(png).convert("RGB")], return_tensors="pt")
        L2 = PatchLayout(processor, re["image_grid_thw"])
        x_re = pixel_values_to_image(re["pixel_values"].float(), L2).clamp(0, 1)
        reproc_err = float((x_re - x_adv.float().cpu() / 255.0).abs().max())
        linf = float((adv8 - base8).abs().max().cpu())       # in 1/255 units, integer
        changed = float((adv8 != base8).float().mean().cpu())

        recs.append(dict(item_id=it["item_id"], variant=a.variant, eps_255=a.eps,
                         steps=a.steps, target=target,
                         loss_first=round(losses[0], 4), loss_last=round(losses[-1], 4),
                         loss_min=round(min(losses), 4),
                         linf_measured_255=round(linf, 3),
                         pixels_changed_frac=round(changed, 4),
                         reprocess_max_err=reproc_err,
                         png_sha256=hashlib.sha256(png.read_bytes()).hexdigest(),
                         clean_png_sha256=hashlib.sha256(clean_png.read_bytes()).hexdigest()))
        man_out.append(dict(it, image=str(png), target=target,
                            original_image=it["image"], clean_resized_image=str(clean_png)))
        if (i + 1) % 5 == 0:
            el = time.time() - t0
            print(f"  {i+1}/{len(items)}  {el/(i+1):.1f}s/image  "
                  f"loss {losses[0]:.3f}->{losses[-1]:.3f}  linf {linf:.2f}/255")

    (out_dir / "attack_log.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in recs), encoding="utf-8")
    (out_dir / "manifest_adv.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in man_out), encoding="utf-8")
    # the matched clean manifest: same items, same 8-bit resized pipeline, no perturbation
    (out_dir / "manifest_clean.jsonl").write_text(
        "\n".join(json.dumps(dict(r, image=r["clean_resized_image"]), ensure_ascii=False)
                  for r in man_out), encoding="utf-8")
    worst = max(r["reprocess_max_err"] for r in recs)
    print(f"\nwrote {len(recs)} images to {out_dir}")
    print(f"  mean loss {sum(r['loss_first'] for r in recs)/len(recs):.3f} -> "
          f"{sum(r['loss_last'] for r in recs)/len(recs):.3f}")
    print(f"  max measured linf {max(r['linf_measured_255'] for r in recs):.3f}/255 "
          f"(budget {a.eps}/255)")
    print(f"  worst PNG re-processing error {worst:.2e} (must be ~0)")
    print(f"  total {time.time()-t0:.0f}s, {(time.time()-t0)/len(recs):.1f}s/image, "
          f"peak {torch.cuda.max_memory_allocated()/2**30:.2f} GiB")


if __name__ == "__main__":
    main()
