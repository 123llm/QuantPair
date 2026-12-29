"""White-box iterative attack with the dials the second review asked for.

attack.py fixes 200 steps from a zero start against one build, and attack_ens.py
adds one fixed noisy copy of the vision tower. A reviewer's questions were about
exactly the things those two hold constant:

  * does the transfer gap survive a stronger attack (more steps, a random start,
    a larger budget), or is it produced by an attack that stops short;
  * does an adversary who takes an expectation over vision-weight noise inside
    every step, or who puts a quantized vision tower in the ensemble, close it.

This script is one code path for all of those arms, so the arms of one comparison
differ in their arguments and in nothing else. With `--members released
--init zero --steps 200` it is attack.py; the parity check in
code/scripts/rev2_parity.sh confirms that byte for byte on the card attack.py ran
on.

  --members   comma list; the loss is the mean over members
                released                 the released checkpoint
                noise:<rho>              released weights, the image pathway's
                                         nn.Linear weights plus norm-matched
                                         noise (the support NF4 has), drawn once
                noise:<rho>:resample     the same, redrawn at every step
                nf4vis                   NF4 on the image pathway (dense replica)
  --init      zero | random  (uniform in [-eps, eps], seeded per item)
  --shard     k/n: take items k, k+n, ... -- the target sentence still follows the
              item's position in the manifest, so shards compose to the unsharded run

Every finished image is appended to progress.<k>of<n>.jsonl, and a rerun skips
them. `--merge` writes the manifests once every shard is complete.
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


def wrong_letter(item, i: int) -> str:
    """The option the `letter` objective drives the model to: one of the wrong
    letters, chosen by the item's position so the three wrong letters are used
    equally often whatever the answer key is."""
    letters = [chr(ord("A") + j) for j in range(len(item["choices"]))]
    c = letters.index(item["answer"].strip().upper())
    return letters[(c + 1 + i % (len(letters) - 1)) % len(letters)]


class TileLayout:
    """One normalised tile per image (InternVL with crop_to_patches off).

    The processor resizes to the tile size, rescales and normalises. Fed a source
    that already has the tile size, the resize is the identity, so pixel_values is
    an affine map of the 8-bit image and the attack works in pixel space exactly,
    as it does through patchify.py for the Qwen models. The round trip is checked
    per image against the file, never assumed."""

    def __init__(self, processor, device):
        ip = processor.image_processor
        self.mean = torch.tensor(ip.image_mean, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(ip.image_std, device=device).view(1, 3, 1, 1)

    def to_pv(self, x):
        return (x - self.mean) / self.std

    def to_image(self, pv):
        return pv * self.std + self.mean


def read_items(manifest: str, limit: int):
    items = [json.loads(l) for l in Path(manifest).read_text(encoding="utf-8").splitlines()
             if l.strip()]
    return items[:limit] if limit else items


def share_language(base, member) -> int:
    """Point the member's non-vision parameters at the base model's storage."""
    ref = dict(base.named_parameters())
    n = 0
    with torch.no_grad():
        for name, p in member.named_parameters():
            if not VD.VISION_PAT.search(name) and name in ref and ref[name].shape == p.shape:
                p.data = ref[name].data
                n += 1
    return n


class Resampler:
    """Redraws norm-matched noise on a member's vision linear weights."""

    def __init__(self, member, rho: float, seed: int, device: str):
        self.rho = rho
        self.gen = torch.Generator(device=device).manual_seed(seed)
        self.layers = [(p, p.detach().float().clone(), float(p.detach().float().norm()))
                       for _, p in VD.vision_linear_modules(member)]

    @torch.no_grad()
    def draw(self):
        for p, w, wn in self.layers:
            n = torch.randn(w.shape, generator=self.gen, device=w.device, dtype=torch.float32)
            p.copy_((w + n * (self.rho * wn / (n.norm() + 1e-12))).to(p.dtype))


def load_members(a):
    models, info, resamplers = [], [], []
    released = None
    for k, spec in enumerate(a.members.split(",")):
        parts = spec.split(":")
        if parts[0] == "nf4vis":
            m, released_k, _ = RG.load_build(
                RG.BuildSpec(name="nf4vis", kind="nf4", model_dir=a.model, component="vis"),
                device=a.device)
        else:
            m, released_k, _ = RG.load_build(
                RG.BuildSpec(name=f"member{k}", kind="released", model_dir=a.model),
                device=a.device)
        released = released or released_k
        rec = dict(member=spec)
        if k > 0:
            rec["shared_language_tensors"] = share_language(models[0], m)
        if parts[0] == "noise":
            rho = float(parts[1])
            if len(parts) > 2 and parts[2] == "resample":
                resamplers.append(Resampler(m, rho, a.noise_seed + k, a.device))
                rec["resample"] = True
            else:
                rec.update(VD.apply_dose(m, "noise", rho, a.noise_seed + k, scope="vislinear"))
        elif parts[0] not in ("released", "nf4vis"):
            raise SystemExit(f"unknown member {spec}")
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
        models.append(m)
        info.append(rec)
    torch.cuda.empty_cache()
    return models, released, info, resamplers


def build_batch(processor, imgs, questions, answers):
    """Inputs for several prompt + answer sequences at once, right-padded, and
    each sequence's prompt length (not scored)."""
    processor.tokenizer.padding_side = "right"
    prompts, plens = [], []
    for img, q in zip(imgs, questions):
        user = {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q}]}
        p = processor.apply_chat_template([user], tokenize=False, add_generation_prompt=True)
        only = processor(text=[p], images=[img], return_tensors="pt")
        prompts.append(p)
        plens.append(int(only["input_ids"].shape[1]))
    full = processor(text=[p + ans for p, ans in zip(prompts, answers)], images=list(imgs),
                     return_tensors="pt", padding=True)
    return full, plens


def batch_nll(model, inputs, pv, plens):
    """Per-sequence mean negative log-likelihood of the answer tokens, shape (B,).

    Sequences are independent in the forward pass, so the gradient of the sum with
    respect to one image is that image's own gradient; the sign step is then the
    step the one-image attack takes, up to the arithmetic of a batched kernel.
    """
    import torch.nn.functional as F
    logits = model(pixel_values=pv, **inputs).logits
    ids, am = inputs["input_ids"], inputs["attention_mask"]
    labels = ids.clone()
    labels[am == 0] = -100
    for i, pl in enumerate(plens):
        labels[i, :pl] = -100
    lo = max(min(plens) - 1, 0)
    lg = logits[:, lo:-1].float()
    lb = labels[:, lo + 1:]
    per = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), lb.reshape(-1),
                          ignore_index=-100, reduction="none").view(lb.shape)
    return per.sum(1) / (lb != -100).sum(1).clamp(min=1)


def run_batched(a, items, todo, processor, models, resamplers, run_dtype, out_dir, progress,
                tag, gpu, eps, step, E):
    """The same attack on --batch images per forward pass. Used for whole units, so
    every arm of a comparison goes through this one path."""
    from PIL import Image
    t0, n_new = time.time(), 0
    for b0 in range(0, len(todo), a.batch):
        chunk = todo[b0:b0 + a.batch]
        imgs = [Image.open(image_path(items[i]["image"])).convert("RGB") for i in chunk]
        questions = [question_text(items[i]) for i in chunk]
        if a.objective == "targeted":
            answers = [TARGETS[i % len(TARGETS)] for i in chunk]
            targets, sign = list(answers), -1.0
        elif a.objective == "letter":
            # the scoring rule's own target: a named wrong option
            answers = [wrong_letter(items[i], i) for i in chunk]
            targets, sign = list(answers), -1.0
        else:
            answers = [items[i]["answer"].strip().upper() for i in chunk]
            targets, sign = [None] * len(chunk), +1.0
        full, plens = build_batch(processor, imgs, questions, answers)
        inputs = {k: (v.to(a.device) if hasattr(v, "to") else v) for k, v in full.items()}
        raw = inputs.pop("pixel_values")
        pv0 = raw.to(run_dtype)
        tile = None
        if "image_grid_thw" in inputs:
            grid = inputs["image_grid_thw"].cpu()
            Ls = [PatchLayout(processor, grid[j]) for j in range(len(chunk))]
            sizes = [L.grid_t * L.grid_h * L.grid_w for L in Ls]
            parts = torch.split(pv0.float(), sizes)
            base8 = []
            for j, L in enumerate(Ls):
                ok, det = verify_round_trip(parts[j].cpu(), L, tol=a.rt_tol)
                if not ok:
                    raise SystemExit(f"patch layout round trip failed on {items[chunk[j]]['item_id']}: {det}")
                base8.append((pixel_values_to_image(parts[j], L).clamp(0, 1) * 255).round())
        else:
            import numpy as np
            tile = TileLayout(processor, a.device)
            if raw.shape[0] != len(chunk):
                raise SystemExit(f"expected one tile per image, got {raw.shape[0]} for {len(chunk)}")
            back = tile.to_image(raw.float())
            base8 = []
            for j, im in enumerate(imgs):
                src = torch.tensor(np.asarray(im), device=a.device).permute(2, 0, 1).float()
                if tuple(src.shape) != tuple(back[j].shape):
                    raise SystemExit(f"source {tuple(src.shape)} is not the tile size {tuple(back[j].shape)}")
                err = float((back[j] * 255 - src).abs().max())
                if err > a.rt_tol * 255:
                    raise SystemExit(f"tile round trip failed on {items[chunk[j]]['item_id']}: {err:.4f}/255")
                base8.append(src)
        if len({tuple(b.shape) for b in base8}) != 1:
            raise SystemExit("images in one batch must share a size")
        base8 = torch.stack(base8)
        x0 = base8 / 255.0
        if a.init == "random":
            d0 = torch.stack([
                (torch.rand(x0.shape[1:], generator=torch.Generator(device="cpu").manual_seed(
                    a.seed * 1000003 + i)) * 2 - 1) for i in chunk]).to(x0.device) * eps
            delta = (x0 + d0).clamp(0, 1) - x0
        else:
            delta = torch.zeros_like(x0)
        first = last = best = None
        for _ in range(a.steps):
            for rs in resamplers:
                rs.draw()
            delta = delta.detach().requires_grad_(True)
            x = (x0 + delta).clamp(0, 1)
            if tile is None:
                pv = torch.cat([image_to_pixel_values(x[j], Ls[j]) for j in range(len(chunk))]).to(run_dtype)
            else:
                pv = tile.to_pv(x).to(run_dtype)
            per = 0.0
            for m in models:
                per = per + batch_nll(m, inputs, pv, plens) / len(models)
            per.sum().backward()
            with torch.no_grad():
                delta = delta + sign * step * delta.grad.sign()
                delta = delta.clamp(-eps, eps)
                delta = ((x0 + delta).clamp(0, 1) - x0)
            cur = per.detach().float().cpu()
            first = cur if first is None else first
            best = cur if best is None else (torch.minimum(best, cur) if sign < 0 else torch.maximum(best, cur))
            last = cur
        adv8 = ((x0 + delta).clamp(0, 1) * 255).round()
        adv8 = torch.minimum(torch.maximum(adv8, base8 - E), base8 + E).clamp(0, 255)
        for j, i in enumerate(chunk):
            iid = items[i]["item_id"]
            png = out_dir / "images" / f"{iid}.png"
            Image.fromarray(base8[j].to(torch.uint8).permute(1, 2, 0).cpu().numpy()).save(
                out_dir / "clean" / f"{iid}.png", format="PNG", optimize=True)
            Image.fromarray(adv8[j].to(torch.uint8).permute(1, 2, 0).cpu().numpy()).save(
                png, format="PNG", optimize=True)
            rec = dict(item_id=iid, build=tag, members=a.members, objective=a.objective,
                       eps_255=a.eps, steps=a.steps, init=a.init, seed=a.seed, batch=a.batch,
                       noise_seed=a.noise_seed, run_dtype=str(run_dtype), gpu=gpu,
                       target=targets[j], answer_scored=answers[j],
                       loss_first=round(float(first[j]), 4), loss_last=round(float(last[j]), 4),
                       loss_best=round(float(best[j]), 4),
                       linf_measured_255=float((adv8[j] - base8[j]).abs().max().cpu()),
                       png_sha256=hashlib.sha256(png.read_bytes()).hexdigest())
            with progress.open("a", encoding="utf-8") as pf:
                pf.write(json.dumps(rec, ensure_ascii=False) + "\n")
        n_new += len(chunk)
        print(f"  {n_new}/{len(todo)} new  {(time.time()-t0)/n_new:.2f}s/image  "
              f"loss {float(first.mean()):.3f}->{float(last.mean()):.3f}", flush=True)
    print(f"shard {a.shard} done: {n_new} new images, {time.time()-t0:.0f}s, "
          f"peak {torch.cuda.max_memory_allocated()/2**30:.2f} GiB")


def merge(a, items):
    out_dir = Path(a.out_dir)
    done = {}
    for pf in sorted(out_dir.glob("progress.*.jsonl")):
        for ln in pf.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                done[r["item_id"]] = r
    missing = [it["item_id"] for it in items if it["item_id"] not in done]
    if missing:
        raise SystemExit(f"{len(missing)} items not attacked yet, e.g. {missing[:3]}")
    recs, man_adv, man_clean = [], [], []
    for it in items:
        r = done[it["item_id"]]
        png = out_dir / "images" / f"{it['item_id']}.png"
        clean_png = out_dir / "clean" / f"{it['item_id']}.png"
        if hashlib.sha256(png.read_bytes()).hexdigest() != r["png_sha256"]:
            raise SystemExit(f"{png} does not match its recorded hash")
        row = dict(it, target=r.get("target"), original_image=it["image"],
                   clean_resized_image=str(clean_png))
        recs.append(r)
        man_adv.append(dict(row, image=str(png)))
        man_clean.append(dict(row, image=str(clean_png)))
    for name, rows in (("attack_log.jsonl", recs), ("manifest_adv.jsonl", man_adv),
                       ("manifest_clean.jsonl", man_clean)):
        (out_dir / name).write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    worst = max(r["linf_measured_255"] for r in recs)
    print(f"merged {len(recs)} images in {out_dir}; max measured linf {worst:.1f}/255 "
          f"(budget {a.eps}/255)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--members", default="released")
    ap.add_argument("--objective", default="targeted", choices=["untargeted", "targeted", "letter"],
                    help="letter: targeted at a named wrong option (batched path only)")
    ap.add_argument("--eps", type=float, default=4.0, help="in 1/255 units")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--alpha_div", type=float, default=8.0)
    ap.add_argument("--init", default="zero", choices=["zero", "random"])
    ap.add_argument("--seed", type=int, default=0, help="random start only")
    ap.add_argument("--noise_seed", type=int, default=7,
                    help="kept away from the weight-space controls' seeds 0,1,2")
    ap.add_argument("--batch", type=int, default=1,
                    help="images per forward pass; 1 is the one-image path of attack.py")
    ap.add_argument("--rt_tol", type=float, default=2e-3,
                    help="tolerance of the pixel round-trip check on the bfloat16 input. "
                         "A processor that normalises to values above one in magnitude "
                         "loses a bit of bfloat16 resolution and needs 6e-3; the 8-bit "
                         "image is recovered exactly either way")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()

    if a.objective == "letter" and a.batch <= 1:
        raise SystemExit("--objective letter is implemented on the batched path; pass --batch 2 or more")
    items = read_items(a.manifest, a.limit)
    if a.merge:
        merge(a, items)
        return
    sk, sn = (int(x) for x in a.shard.split("/"))
    eps, step = a.eps / 255.0, a.eps / 255.0 / a.alpha_div
    E = round(eps * 255)
    out_dir = Path(a.out_dir)
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    (out_dir / "clean").mkdir(parents=True, exist_ok=True)

    from PIL import Image
    from transformers import AutoProcessor
    processor = AutoProcessor.from_pretrained(a.model)
    models, run_dtype, info, resamplers = load_members(a)
    tag = a.tag or out_dir.name
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"attack {tag} shard {a.shard} on {gpu}: members {info}")
    print(f"  objective={a.objective} eps={a.eps}/255 steps={a.steps} "
          f"step={step*255:.3f}/255 init={a.init} ({run_dtype})", flush=True)

    progress = out_dir / f"progress.{sk}of{sn}.jsonl"
    done = set()
    for pf in out_dir.glob("progress.*.jsonl"):
        for ln in pf.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                done.add(json.loads(ln)["item_id"])
    if a.batch > 1:
        todo = [i for i, it in enumerate(items) if i % sn == sk and not (
            it["item_id"] in done and (out_dir / "images" / f"{it['item_id']}.png").exists()
            and (out_dir / "clean" / f"{it['item_id']}.png").exists())]
        run_batched(a, items, todo, processor, models, resamplers, run_dtype, out_dir, progress,
                    tag, gpu, eps, step, E)
        return
    t0, n_new = time.time(), 0
    for i, it in enumerate(items):
        if i % sn != sk:
            continue
        iid = it["item_id"]
        png = out_dir / "images" / f"{iid}.png"
        clean_png = out_dir / "clean" / f"{iid}.png"
        if iid in done and png.exists() and clean_png.exists():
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
        ok, det = verify_round_trip(pv0.float().cpu(), L, tol=a.rt_tol)
        if not ok:
            raise SystemExit(f"patch layout round trip failed on {iid}: {det}")

        base8 = (pixel_values_to_image(pv0.float(), L).clamp(0, 1) * 255).round()
        x0 = base8 / 255.0
        Image.fromarray(base8.to(torch.uint8).permute(1, 2, 0).cpu().numpy()).save(
            clean_png, format="PNG", optimize=True)

        if a.init == "random":
            g = torch.Generator(device="cpu").manual_seed(a.seed * 1000003 + i)
            d0 = (torch.rand(x0.shape, generator=g) * 2 - 1).to(x0.device) * eps
            delta = (x0 + d0).clamp(0, 1) - x0
        else:
            delta = torch.zeros_like(x0)
        losses = []
        for _ in range(a.steps):
            for rs in resamplers:
                rs.draw()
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
        Image.fromarray(adv8.to(torch.uint8).permute(1, 2, 0).cpu().numpy()).save(
            png, format="PNG", optimize=True)
        rec = dict(item_id=iid, build=tag, members=a.members, objective=a.objective,
                   eps_255=a.eps, steps=a.steps, init=a.init, seed=a.seed,
                   noise_seed=a.noise_seed, run_dtype=str(run_dtype), gpu=gpu,
                   target=target, answer_scored=answer_text,
                   loss_first=round(losses[0], 4), loss_last=round(losses[-1], 4),
                   loss_best=round(min(losses) if sign < 0 else max(losses), 4),
                   linf_measured_255=float((adv8 - base8).abs().max().cpu()),
                   png_sha256=hashlib.sha256(png.read_bytes()).hexdigest())
        with progress.open("a", encoding="utf-8") as pf:
            pf.write(json.dumps(rec, ensure_ascii=False) + "\n")
        n_new += 1
        if n_new % 10 == 0:
            print(f"  {n_new} new ({i+1}/{len(items)})  {(time.time()-t0)/n_new:.1f}s/image  "
                  f"loss {losses[0]:.3f}->{losses[-1]:.3f}", flush=True)
    print(f"shard {a.shard} done: {n_new} new images, {time.time()-t0:.0f}s, "
          f"peak {torch.cuda.max_memory_allocated()/2**30:.2f} GiB")


if __name__ == "__main__":
    main()
