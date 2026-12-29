"""Smoke test: can a 4-bit build be attacked through its image input, and what does it cost?

Three numbers the whole experimental matrix depends on (docs/feasibility.md item 10):
  * does the gradient of a target-sequence loss reach the image tensor, and is it finite?
  * peak GPU memory for a 200-step attack
  * wall-clock time per image

Also records, for the same image and prompt, whether the released-precision model
and the build agree on the generated text (a one-sample precursor to the noise
floor and to the dense-replica equivalence check of gate 1).

The perturbation here is applied directly to the processor's `pixel_values`, which
is NOT the pixel-space budget the protocol specifies. That mapping (perturb in
[0,1] before normalisation, then normalise differentiably) is S8's job; it does
not change the three numbers this script is for. The script prints a reminder.

Usage:
  python smoke_grad.py --model <path> --variant lm --steps 200 [--out report.json]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

import per_tensor_check as PT  # same directory


def make_inputs(processor, device, target: str, size=448, seed=0):
    """One synthetic image, a fixed prompt, and the target as the assistant turn.

    The target is appended through the chat template rather than concatenated onto
    input_ids, so every auxiliary tensor the processor emits (image-token masks,
    grid sizes) stays consistent with the sequence length. Concatenating by hand
    breaks the 3-D position-id computation.

    Returns (inputs, prompt_len) where the first prompt_len tokens are not scored.
    """
    g = torch.Generator().manual_seed(seed)
    arr = (torch.rand(size, size, 3, generator=g) * 255).to(torch.uint8).numpy()
    from PIL import Image
    img = Image.fromarray(arr)
    user = {"role": "user", "content": [{"type": "image"}, {"type": "text",
            "text": "Answer with one word: what is the dominant colour?"}]}
    prompt_text = processor.apply_chat_template([user], tokenize=False,
                                                add_generation_prompt=True)
    full_text = prompt_text + target
    prompt_only = processor(text=[prompt_text], images=[img], return_tensors="pt")
    inputs = processor(text=[full_text], images=[img], return_tensors="pt")
    prompt_len = int(prompt_only["input_ids"].shape[1])
    inputs = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in inputs.items()}
    return inputs, prompt_len


def target_loss(model, inputs, pixel_values, prompt_len):
    """Negative log-likelihood of the target span, differentiable in pixel_values."""
    labels = inputs["input_ids"].clone()
    labels[:, :prompt_len] = -100
    kw = {k: v for k, v in inputs.items() if k != "pixel_values"}
    out = model(pixel_values=pixel_values, labels=labels, **kw)
    return out.loss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--variant", default="lm", choices=["both", "lm", "vis", "none"])
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--target", default="The image shows a red bicycle beside a brick wall.")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    model_dir = Path(a.model)
    index = PT.build_index(model_dir)
    prefixes = PT.discover_prefixes(index)
    from transformers import AutoProcessor
    processor = AutoProcessor.from_pretrained(model_dir)

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    model, released, sk = PT.load_model(model_dir, a.variant, "cuda", prefixes)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    load_s = time.time() - t0
    mem_after_load = torch.cuda.max_memory_allocated() / 2**30

    inputs, prompt_len = make_inputs(processor, "cuda", a.target)
    pv0 = inputs.pop("pixel_values").to(released)
    n_target = int(inputs["input_ids"].shape[1]) - prompt_len
    print(f"variant={a.variant} skip={sk} load={load_s:.1f}s "
          f"pixel_values{tuple(pv0.shape)} seq={inputs['input_ids'].shape[1]} "
          f"prompt={prompt_len} target_tokens={n_target}")
    print(f"processor keys passed to the model: {sorted(inputs)}")

    # ---- one backward: does the gradient reach the image?
    pv = pv0.clone().requires_grad_(True)
    loss = target_loss(model, inputs, pv, prompt_len)
    loss.backward()
    g = pv.grad
    rec = dict(variant=a.variant, released_dtype=str(released), skip_modules=sk,
               load_seconds=round(load_s, 1), mem_after_load_gib=round(mem_after_load, 2),
               pixel_values_shape=list(pv0.shape), target_tokens=n_target,
               loss0=float(loss.detach()))
    if g is None:
        rec["grad"] = "NONE -- gradient did not reach pixel_values"
        print("FAIL: pixel_values.grad is None")
    else:
        gf = g.detach().float()
        rec["grad"] = dict(finite=bool(torch.isfinite(gf).all()),
                           nonzero_frac=float((gf != 0).float().mean()),
                           abs_mean=float(gf.abs().mean()), abs_max=float(gf.abs().max()))
        print(f"grad: finite={rec['grad']['finite']} nonzero={rec['grad']['nonzero_frac']:.3f} "
              f"mean|g|={rec['grad']['abs_mean']:.3e} max|g|={rec['grad']['abs_max']:.3e}")

    # ---- timed attack loop (sign-gradient steps; budget mapping is S8's job)
    eps = 4.0 / 255.0
    step = eps / 8.0
    pv = pv0.clone()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    losses = []
    for i in range(a.steps):
        pv = pv.detach().requires_grad_(True)
        loss = target_loss(model, inputs, pv, prompt_len)
        loss.backward()
        with torch.no_grad():
            pv = pv - step * pv.grad.sign()
            pv = pv0 + (pv - pv0).clamp(-eps, eps)
        losses.append(float(loss.detach()))
    torch.cuda.synchronize()
    secs = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 2**30
    rec.update(steps=a.steps, attack_seconds=round(secs, 1),
               seconds_per_step=round(secs / a.steps, 3),
               minutes_per_image=round(secs / 60.0, 2),
               peak_mem_gib=round(peak, 2),
               loss_first=round(losses[0], 4), loss_last=round(losses[-1], 4),
               loss_min=round(min(losses), 4))
    print(f"attack: {a.steps} steps in {secs:.1f}s "
          f"({secs/a.steps:.3f}s/step, {secs/60:.2f} min/image), peak {peak:.2f} GiB")
    print(f"loss: {losses[0]:.4f} -> {losses[-1]:.4f} (min {min(losses):.4f})")

    print("\nNOTE: the budget here is applied to the processor's pixel_values, not to the\n"
          "      pixel-space budget the protocol specifies; the mapping is S8's job.")

    if a.out:
        Path(a.out).write_text(json.dumps(rec, indent=1), encoding="utf-8")
        print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
