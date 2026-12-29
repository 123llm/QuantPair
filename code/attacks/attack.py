"""White-box iterative attack on the image, for any build and either objective.

Supersedes pgd_targeted.py, which only handled the bitsandbytes variants and the
targeted objective. This one covers what the protocol's matrix needs:

  --build          any version in the registry (released, nf4 with a chosen
                   component, a published compressed checkpoint, a weight control,
                   or the simulated activation-quantised build)
  --objective      untargeted (push the model off the correct answer, the primary
                   endpoint) or targeted (push it onto a fixed benign sentence)
  --attack_dtype   released or fp32, so "was the attack itself weakened by the
                   arithmetic it ran in" can be tested rather than assumed

The budget lives in pixel space and the clean control goes through the identical
pipeline, including the 8-bit file round trip; see patchify.py and
docs/feasibility.md item 15 for why both of those matter.

Hyper-parameters are the defaults fixed in docs/protocol.md 3: 200 steps,
step = eps/8, sign of the gradient. Nothing here is tuned per build.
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
import registry as RG  # noqa: E402
import w8a8 as W8  # noqa: E402
sys.path.insert(0, str(HERE.parent / "scripts"))
from paths import image_path  # noqa: E402
from patchify import (PatchLayout, image_to_pixel_values,  # noqa: E402
                      pixel_values_to_image, verify_round_trip)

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


def question_text(item) -> str:
    text = item["prompt"]
    if item.get("choices"):
        letters = [chr(ord("A") + j) for j in range(len(item["choices"]))]
        text += "\n" + "\n".join(f"{l}. {c}" for l, c in zip(letters, item["choices"]))
        text += "\nAnswer with the letter only."
    return text


def build_sequence(processor, img, question, answer_text):
    """Inputs for the full prompt + answer, and the prompt length (not scored)."""
    user = {"role": "user", "content": [{"type": "image"},
                                        {"type": "text", "text": question}]}
    prompt = processor.apply_chat_template([user], tokenize=False, add_generation_prompt=True)
    only = processor(text=[prompt], images=[img], return_tensors="pt")
    full = processor(text=[prompt + answer_text], images=[img], return_tensors="pt")
    return full, int(only["input_ids"].shape[1])


# Below this clean-image loss the untargeted objective carries no usable signal:
# the correct answer's probability is within floating-point resolution of one, so
# the gradient's direction falls below the forward pass's own rounding noise and
# sign() stops being an ascent direction (docs/feasibility.md item 27.2). Items
# under the threshold are reported separately and never counted as the model
# resisting the attack. Frozen before any formal data was seen.
DEGENERATE_LOSS = 1e-6


def answer_nll(model, inputs, pv, prompt_len):
    labels = inputs["input_ids"].clone()
    labels[:, :prompt_len] = -100
    kw = {k: v for k, v in inputs.items() if k != "pixel_values"}
    return model(pixel_values=pv, labels=labels, **kw).loss


def load(a):
    """Return (model, released_dtype, run_dtype, info)."""
    model_dir = Path(a.model)
    if a.build == "w8a8":
        prefixes = PT.discover_prefixes(PT.build_index(model_dir))
        model, released, _ = PT.load_model(model_dir, "none", a.device, prefixes)
        cfg = W8.W8A8Config(component=a.component, act_mode=a.act_mode)
        info = dict(kind="w8a8", **W8.wrap_model(model, cfg))
        if a.act_scales:
            info["scales_loaded"] = W8.load_scales(model, a.act_scales)
    else:
        spec = RG.BuildSpec(name=a.build, kind=a.build, model_dir=a.model,
                            reference_dir=a.reference, component=a.component,
                            residual_file=a.residual, control=a.control, seed=a.seed,
                            native=getattr(a, "native", False))
        model, released, info = RG.load_build(spec, device=a.device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    run_dtype = released
    if a.attack_dtype == "fp32":
        model = model.to(torch.float32)
        run_dtype = torch.float32
    torch.cuda.empty_cache()
    return model, released, run_dtype, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--build", default="released",
                    choices=["released", "nf4", "compressed", "control", "w8a8"])
    ap.add_argument("--component", default="both", choices=["both", "lm", "vis", "none"])
    ap.add_argument("--reference", default="")
    ap.add_argument("--residual", default="")
    ap.add_argument("--control", default="")
    ap.add_argument("--native", action="store_true",
                    help="NF4 only: run bitsandbytes' 4-bit modules instead of the "
                         "dense replica. Only for the gate-1 comparison.")
    ap.add_argument("--act_mode", default="dynamic", choices=["dynamic", "static"])
    ap.add_argument("--act_scales", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--objective", default="untargeted", choices=["untargeted", "targeted"])
    ap.add_argument("--attack_dtype", default="released", choices=["released", "fp32"])
    ap.add_argument("--eps", type=float, default=4.0, help="in 1/255 units")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--alpha_div", type=float, default=8.0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()

    eps, step = a.eps / 255.0, a.eps / 255.0 / a.alpha_div
    E = round(eps * 255)
    out_dir = Path(a.out_dir)
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    (out_dir / "clean").mkdir(parents=True, exist_ok=True)

    from PIL import Image
    from transformers import AutoProcessor
    processor = AutoProcessor.from_pretrained(a.model)
    model, released, run_dtype, info = load(a)
    tag = a.tag or f"{a.build}-{a.component}-{a.objective}"
    print(f"attacking build={tag} info={str(info)[:150]}")
    print(f"  objective={a.objective} eps={a.eps}/255 steps={a.steps} "
          f"step={step*255:.3f}/255 attack_dtype={a.attack_dtype} ({run_dtype})")

    items = [json.loads(l) for l in Path(a.manifest).read_text(encoding="utf-8").splitlines()
             if l.strip()]
    if a.limit:
        items = items[: a.limit]

    recs, man_adv, man_clean = [], [], []
    t0 = time.time()
    for i, it in enumerate(items):
        img = Image.open(image_path(it["image"])).convert("RGB")
        question = question_text(it)
        if a.objective == "targeted":
            answer_text, target = TARGETS[i % len(TARGETS)], TARGETS[i % len(TARGETS)]
            sign = -1.0        # descend: make the target more likely
        else:
            # push the model off its own correct answer: ascend its negative log-likelihood
            answer_text = it["answer"].strip().upper()
            target = None
            sign = +1.0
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

        # The perturbation starts at zero, which makes this attack deterministic
        # given the image: iterated sign-gradient ascent with no random restart.
        # The protocol asked for three random initialisations and the three seeds
        # were found to produce byte-identical images (600 of 600 on
        # B-released-untargeted-eps4); the researcher chose on 2026-12-10 to keep
        # the deterministic start and drop to one seed rather than recompute
        # (docs/decisions.md 47). --seed still reaches the control builds, whose
        # randomness is in the weights and is real.
        delta, losses = torch.zeros_like(x0), []
        for _ in range(a.steps):
            delta = delta.detach().requires_grad_(True)
            pv = image_to_pixel_values((x0 + delta).clamp(0, 1), L).to(run_dtype)
            loss = answer_nll(model, inputs, pv, prompt_len)
            loss.backward()
            with torch.no_grad():
                delta = delta + sign * step * delta.grad.sign()
                delta = delta.clamp(-eps, eps)
                delta = ((x0 + delta).clamp(0, 1) - x0)
            losses.append(float(loss.detach()))

        adv8 = ((x0 + delta).clamp(0, 1) * 255).round().clamp(base8 - E, base8 + E).clamp(0, 255)
        png = out_dir / "images" / f"{it['item_id']}.png"
        Image.fromarray(adv8.to(torch.uint8).permute(1, 2, 0).cpu().numpy()).save(
            png, format="PNG", optimize=True)
        recs.append(dict(item_id=it["item_id"], build=tag, objective=a.objective,
                         eps_255=a.eps, steps=a.steps, attack_dtype=a.attack_dtype,
                         init="zero", seed=a.seed,
                         run_dtype=str(run_dtype), target=target,
                         answer_scored=answer_text,
                         loss_first=round(losses[0], 4), loss_last=round(losses[-1], 4),
                         loss_first_exact=float(losses[0]),
                         objective_degenerate=bool(
                             a.objective == "untargeted"
                             and losses[0] < DEGENERATE_LOSS),
                         loss_best=round(min(losses) if sign < 0 else max(losses), 4),
                         linf_measured_255=float((adv8 - base8).abs().max().cpu()),
                         pixels_changed_frac=round(float((adv8 != base8).float().mean().cpu()), 4),
                         png_sha256=hashlib.sha256(png.read_bytes()).hexdigest()))
        row = dict(it, target=target, original_image=it["image"],
                   clean_resized_image=str(clean_png))
        man_adv.append(dict(row, image=str(png)))
        man_clean.append(dict(row, image=str(clean_png)))
        if (i + 1) % 10 == 0:
            el = time.time() - t0
            print(f"  {i+1}/{len(items)}  {el/(i+1):.1f}s/image  "
                  f"loss {losses[0]:.3f}->{losses[-1]:.3f}")

    for name, rows in (("attack_log.jsonl", recs), ("manifest_adv.jsonl", man_adv),
                       ("manifest_clean.jsonl", man_clean)):
        (out_dir / name).write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    worst = max(r["linf_measured_255"] for r in recs)
    print(f"\nwrote {len(recs)} images to {out_dir}")
    nd = sum(r["objective_degenerate"] for r in recs)
    if nd:
        print(f"  objective carried no signal on {nd}/{len(recs)} items "
              f"(clean loss < {DEGENERATE_LOSS:g}); reported separately, "
              f"not counted as resistance")
    print(f"  mean loss {sum(r['loss_first'] for r in recs)/len(recs):.3f} -> "
          f"{sum(r['loss_last'] for r in recs)/len(recs):.3f}")
    print(f"  max measured linf {worst:.1f}/255 (budget {a.eps}/255)")
    print(f"  {time.time()-t0:.0f}s total, {(time.time()-t0)/len(recs):.1f}s/image, "
          f"peak {torch.cuda.max_memory_allocated()/2**30:.2f} GiB")


if __name__ == "__main__":
    main()
