"""The same white-box attack, averaged over two copies of the model whose vision
towers differ -- an adversary who expects the image pathway to have been disturbed.

Everything except the loss is the attack of attack.py: 200 steps, step = eps/8,
sign of the gradient, perturbation starting at zero, the same pixel-space budget
and the same 8-bit file round trip. The only change is that the gradient is taken
through

    L = (1/K) * sum_k  L_k(x'),

where member 0 is the released checkpoint and the others are the released weights
with norm-matched random noise on the vision tower's linear weights
(code/builds/vision_dose.py). No member is a deployment build: the attacker is
assumed to know that the device may disturb the image pathway, not which build it
runs or by how much. That is the weakest knowledge assumption under which the
question "does the transfer loss survive an attacker who expects it" can be asked.

Usage mirrors attack.py:
  python attack_ens.py --model <dir> --manifest <jsonl> --out_dir <dir> \
      --objective targeted --eps 4 --steps 200 --dose 0.036 --members 2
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
import registry as RG  # noqa: E402
import vision_dose as VD  # noqa: E402
sys.path.insert(0, str(HERE.parent / "scripts"))
from paths import image_path  # noqa: E402
from patchify import (PatchLayout, image_to_pixel_values,  # noqa: E402
                      pixel_values_to_image, verify_round_trip)
from attack import TARGETS, answer_nll, build_sequence, question_text  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--objective", default="targeted", choices=["untargeted", "targeted"])
    ap.add_argument("--eps", type=float, default=4.0, help="in 1/255 units")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--alpha_div", type=float, default=8.0)
    ap.add_argument("--members", type=int, default=2,
                    help="ensemble size including the released checkpoint")
    ap.add_argument("--dose", type=float, default=0.036,
                    help="relative Frobenius norm of the vision-weight noise on "
                         "every member after the first")
    ap.add_argument("--dose_seed", type=int, default=7,
                    help="kept away from the weight-space controls' seeds 0,1,2")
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

    models, doses = [], []
    for k in range(a.members):
        m, released, _ = RG.load_build(
            RG.BuildSpec(name=f"member{k}", kind="released", model_dir=a.model),
            device=a.device)
        if k > 0:
            # The members differ only in the vision tower, so the language side
            # is shared rather than copied. Two full copies of a 2 B model put
            # this 16 GB card at its limit, and the driver's paging then cost a
            # factor of three in step time.
            base = dict(models[0].named_parameters())
            shared = 0
            with torch.no_grad():
                for name, p in m.named_parameters():
                    if not VD.VISION_PAT.search(name) and name in base:
                        p.data = base[name].data
                        shared += 1
            doses.append(dict(shared_language_tensors=shared,
                              **VD.apply_dose(m, "noise", a.dose, a.dose_seed + k)))
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
        models.append(m)
    torch.cuda.empty_cache()
    run_dtype = released
    torch.cuda.empty_cache()
    tag = a.tag or f"ens{a.members}-dose{a.dose:g}"
    print(f"ensemble attack {tag}: {a.members} members, doses {doses}")
    print(f"  objective={a.objective} eps={a.eps}/255 steps={a.steps} "
          f"step={step*255:.3f}/255 ({run_dtype})")

    items = [json.loads(l) for l in Path(a.manifest).read_text(encoding="utf-8").splitlines()
             if l.strip()]
    if a.limit:
        items = items[: a.limit]

    # This run takes hours and the machine it runs on has gone down mid-run, so
    # each image's record is appended as it is produced and a restart picks up
    # the images whose files are already there.
    progress = out_dir / "progress.jsonl"
    recs, man_adv, man_clean = [], [], []
    done: dict = {}
    if progress.exists():
        for ln in progress.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                done[r["item_id"]] = r
        print(f"resuming: {len(done)} images already attacked")
    t0 = time.time()
    for i, it in enumerate(items):
        iid = it["item_id"]
        png = out_dir / "images" / f"{iid}.png"
        clean_png = out_dir / "clean" / f"{iid}.png"
        if iid in done and png.exists() and clean_png.exists():
            recs.append(done[iid])
            row = dict(it, target=done[iid].get("target"), original_image=it["image"],
                       clean_resized_image=str(clean_png))
            man_adv.append(dict(row, image=str(png)))
            man_clean.append(dict(row, image=str(clean_png)))
            continue
        img = Image.open(image_path(it["image"])).convert("RGB")
        question = question_text(it)
        if a.objective == "targeted":
            answer_text = target = TARGETS[i % len(TARGETS)]
            sign = -1.0
        else:
            answer_text, target, sign = it["answer"].strip().upper(), None, +1.0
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

        delta, losses = torch.zeros_like(x0), []
        for _ in range(a.steps):
            delta = delta.detach().requires_grad_(True)
            pv = image_to_pixel_values((x0 + delta).clamp(0, 1), L).to(run_dtype)
            tot = 0.0
            for m in models:
                tot = tot + answer_nll(m, inputs, pv, prompt_len) / len(models)
            tot.backward()
            with torch.no_grad():
                delta = delta + sign * step * delta.grad.sign()
                delta = delta.clamp(-eps, eps)
                delta = ((x0 + delta).clamp(0, 1) - x0)
            losses.append(float(tot.detach()))

        adv8 = ((x0 + delta).clamp(0, 1) * 255).round().clamp(base8 - E, base8 + E).clamp(0, 255)
        png = out_dir / "images" / f"{it['item_id']}.png"
        Image.fromarray(adv8.to(torch.uint8).permute(1, 2, 0).cpu().numpy()).save(
            png, format="PNG", optimize=True)
        rec = dict(item_id=it["item_id"], build=tag, objective=a.objective,
                   eps_255=a.eps, steps=a.steps, members=a.members,
                   dose=a.dose, dose_seed=a.dose_seed, init="zero",
                   run_dtype=str(run_dtype), target=target,
                   answer_scored=answer_text,
                   loss_first=round(losses[0], 4), loss_last=round(losses[-1], 4),
                   linf_measured_255=float((adv8 - base8).abs().max().cpu()),
                   png_sha256=hashlib.sha256(png.read_bytes()).hexdigest())
        recs.append(rec)
        with progress.open("a", encoding="utf-8") as pf:
            pf.write(json.dumps(rec, ensure_ascii=False) + "\n")
        row = dict(it, target=target, original_image=it["image"],
                   clean_resized_image=str(clean_png))
        man_adv.append(dict(row, image=str(png)))
        man_clean.append(dict(row, image=str(clean_png)))
        if (i + 1) % 10 == 0:
            el = time.time() - t0
            print(f"  {i+1}/{len(items)}  {el/(i+1):.1f}s/image  "
                  f"loss {losses[0]:.3f}->{losses[-1]:.3f}", flush=True)

    for name, rows in (("attack_log.jsonl", recs), ("manifest_adv.jsonl", man_adv),
                       ("manifest_clean.jsonl", man_clean)):
        (out_dir / name).write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    print(f"\nwrote {len(recs)} images to {out_dir}")
    print(f"  max measured linf {max(r['linf_measured_255'] for r in recs):.1f}/255 "
          f"(budget {a.eps}/255)")
    print(f"  {time.time()-t0:.0f}s total, {(time.time()-t0)/len(recs):.1f}s/image, "
          f"peak {torch.cuda.max_memory_allocated()/2**30:.2f} GiB")


if __name__ == "__main__":
    main()
