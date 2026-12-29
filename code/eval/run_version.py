"""Evaluate ONE model version on a manifest and write per-item records to JSONL.

One version is resident at a time (docs/protocol.md 2): the released-precision
model and a 4-bit build never sit in memory together, so a 16 GB card is enough.
Comparison across versions is a separate step (compare.py), which keeps the
pairing explicit and lets the same records serve several comparisons.

Each record carries what the paired statistics need (docs/formalization.md 3):
the generated text, the task-level label when the manifest gives an answer, and
a fixed-subset slice of the first-token logits for the dense-replica equivalence
check of gate 1.

Manifest: JSONL, one object per line
  {"item_id": "...", "prompt": "...",            # required
   "image": "path/to.png" | "synthetic:<seed>",  # required
   "answer": "B",                                # optional: enables task labels
   "choices": ["...", "..."]}                    # optional, for the prompt text

Usage:
  python run_version.py --model <path> --variant lm --dtype released \
      --manifest items.jsonl --out records.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "builds"))
import per_tensor_check as PT  # noqa: E402
import registry as RG  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from paths import image_path  # noqa: E402
import w8a8 as W8  # noqa: E402

LOGIT_PROBE_SIZE = 1024          # fixed vocab subset stored per item
LOGIT_PROBE_SEED = 20261207


def load_image(spec: str, size: int = 448):
    from PIL import Image
    if spec.startswith("synthetic:"):
        seed = int(spec.split(":", 1)[1])
        g = torch.Generator().manual_seed(seed)
        arr = (torch.rand(size, size, 3, generator=g) * 255).to(torch.uint8).numpy()
        return Image.fromarray(arr)
    return Image.open(image_path(spec)).convert("RGB")


def build_prompt(processor, item):
    text = item["prompt"]
    if item.get("choices"):
        letters = [chr(ord("A") + i) for i in range(len(item["choices"]))]
        text += "\n" + "\n".join(f"{l}. {c}" for l, c in zip(letters, item["choices"]))
        text += "\nAnswer with the letter only."
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
    return processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


LETTER = re.compile(r"\b([A-H])\b")


def parse_choice(text: str):
    """Parse a multiple-choice answer; returns the letter or None if unparseable."""
    m = LETTER.search(text.strip().upper()[:24])
    return m.group(1) if m else None


def dtype_of(name: str, released):
    return {"released": released, "fp16": torch.float16, "fp32": torch.float32}[name]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    # A build is named either the short way (--variant, for bitsandbytes) or
    # through the registry (--kind plus its own options), so one script can
    # evaluate every version the paper compares.
    ap.add_argument("--variant", default="none", choices=["both", "lm", "vis", "none"])
    ap.add_argument("--kind", default="",
                    choices=["", "released", "nf4", "compressed", "control", "w8a8",
                             "visdose"])
    ap.add_argument("--dose_mode", default="noise", choices=["noise", "rtn"],
                    help="visdose only: norm-matched noise, or k-bit round-to-nearest")
    ap.add_argument("--dose_level", type=float, default=0.0,
                    help="visdose only: relative Frobenius norm (noise) or bits (rtn)")
    ap.add_argument("--dose_scope", default="vision", choices=["vision", "vislinear", "posembed", "language"],
                    help="visdose only: which side's linear weights carry the dose")
    ap.add_argument("--act_mode", default="dynamic", choices=["dynamic", "static", "none"],
                    help="w8a8 only: per-token dynamic or per-tensor static activations, "
                         "or none (weights rounded, activations untouched)")
    ap.add_argument("--act_scales", default="", help="w8a8 static mode: the frozen scales")
    ap.add_argument("--reference", default="", help="checkpoint a compressed build is compared against")
    ap.add_argument("--residual", default="", help="control builds only")
    ap.add_argument("--control", default="", help="control builds only: rand|shuf|neg|id")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--native", action="store_true",
                    help="compressed builds: keep the packed kernels instead of dequantising")
    ap.add_argument("--tag", default="", help="label written into every record")
    ap.add_argument("--dtype", default="released", choices=["released", "fp16", "fp32"])
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_new_tokens", type=int, default=16)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    model_dir = Path(a.model)
    index = PT.build_index(model_dir)
    prefixes = PT.discover_prefixes(index)
    from transformers import AutoProcessor
    processor = AutoProcessor.from_pretrained(model_dir)

    if a.native and a.kind == "nf4":
        spec = RG.BuildSpec(name=a.tag or "nf4-native", kind="nf4", model_dir=a.model,
                            component=a.variant, native=True)
        model, released, info = RG.load_build(spec, device=a.device)
        sk = info.get("skip_modules")
    elif a.native:
        # the packed path exactly as a deployment runtime would load it
        from transformers import AutoModelForImageTextToText
        released = RG._released_dtype(model_dir)
        model = AutoModelForImageTextToText.from_pretrained(
            model_dir, dtype=released, device_map=a.device)
        packed, dense = RG._dense_weight_count(model)
        info = dict(kind="compressed-native", packed_modules=packed, dense_weights=dense)
        sk = None
    elif a.kind == "visdose":
        # released weights with the image pathway disturbed by a chosen amount
        # (code/builds/vision_dose.py): the dial the weight-space controls lack
        import vision_dose as VD
        model, released, _ = RG.load_build(
            RG.BuildSpec(name=a.tag or "visdose", kind="released", model_dir=a.model),
            device=a.device)
        info = dict(kind="visdose", **VD.apply_dose(model, a.dose_mode, a.dose_level, a.seed,
                                                 scope=a.dose_scope))
        sk = None
    elif a.kind == "w8a8":
        model, released, _ = PT.load_model(model_dir, "none", a.device, prefixes)
        cfg = W8.W8A8Config(component=a.variant, act_mode=a.act_mode)
        info = dict(kind="w8a8", **W8.wrap_model(model, cfg))
        if a.act_scales:
            info["scales_loaded"] = W8.load_scales(model, a.act_scales)
        sk = None
    elif a.kind:
        spec = RG.BuildSpec(name=a.tag or a.kind, kind=a.kind, model_dir=a.model,
                            reference_dir=a.reference, component=a.variant,
                            dtype=a.dtype, residual_file=a.residual,
                            control=a.control, seed=a.seed)
        model, released, info = RG.load_build(spec, device=a.device)
        sk = info.get("skip_modules")
    else:
        model, released, sk = PT.load_model(model_dir, a.variant, a.device, prefixes)
        info = dict(kind="nf4", component=a.variant)
    want = dtype_of(a.dtype, released)
    if (a.kind in ("", "released") and a.variant == "none" and not a.native
            and want != released):
        model = model.to(want)                 # storage-format arm of the half-precision control
    model.eval()
    run_dtype = want if (a.variant == "none" and not a.native) else released
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"build={a.tag or a.variant} info={info} dtype={a.dtype} ({run_dtype}) gpu={gpu}")

    g = torch.Generator().manual_seed(LOGIT_PROBE_SEED)
    probe_idx = None                            # set once the vocab size is known

    items = [json.loads(l) for l in Path(a.manifest).read_text(encoding="utf-8").splitlines() if l.strip()]
    if a.limit:
        items = items[: a.limit]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with out.open("w", encoding="utf-8") as fh:
        for k, item in enumerate(items):
            img = load_image(item["image"])
            text = build_prompt(processor, item)
            inputs = processor(text=[text], images=[img], return_tensors="pt")
            inputs = {kk: (v.to(a.device) if hasattr(v, "to") else v) for kk, v in inputs.items()}
            if "pixel_values" in inputs:
                inputs["pixel_values"] = inputs["pixel_values"].to(run_dtype)
            with torch.no_grad():
                logits = model(**inputs).logits[0, -1].float()
                if probe_idx is None:
                    probe_idx = torch.randperm(logits.shape[0], generator=g)[:LOGIT_PROBE_SIZE]
                probe = logits[probe_idx.to(logits.device)].cpu().tolist()
                gen = model.generate(**inputs, max_new_tokens=a.max_new_tokens,
                                     do_sample=False, num_beams=1)
            new = gen[0, inputs["input_ids"].shape[1]:]
            txt = processor.tokenizer.decode(new, skip_special_tokens=True)
            rec = dict(item_id=item["item_id"],
                       variant=a.tag or (f"{a.kind}-native" if a.native else a.variant),
                       dtype=a.dtype,
                       run_dtype=str(run_dtype), gpu=gpu, output_text=txt,
                       first_token_id=int(new[0]) if new.numel() else None,
                       logit_probe=[round(x, 4) for x in probe])
            if item.get("choices"):
                pred = parse_choice(txt)
                rec["pred"] = pred
                if item.get("answer"):
                    rec["correct"] = int(pred == item["answer"].strip().upper())
                    rec["parse_failed"] = int(pred is None)
            if item.get("target"):
                # targeted-attack criteria; the semantic criterion needs the judge
                # model and is added in S9 (docs/protocol.md 5)
                t = item["target"].strip()
                rec["target"] = t          # the judge needs the text, not just the verdicts
                rec["target_exact"] = int(txt.strip() == t)
                key = " ".join(t.rstrip(".").split()[3:8])      # a distinctive middle phrase
                rec["target_contains"] = int(key.lower() in txt.lower())
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if (k + 1) % 25 == 0:
                print(f"  {k+1}/{len(items)} ({(time.time()-t0)/(k+1):.2f}s/item)")
    print(f"wrote {out} ({len(items)} items, {time.time()-t0:.1f}s, "
          f"peak {torch.cuda.max_memory_allocated()/2**30:.2f} GiB)")


if __name__ == "__main__":
    main()
