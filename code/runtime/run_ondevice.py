"""The on-device runtime arm: what a deployment runtime actually feeds its vision
tower, and what that costs.

This arm answers H3b. The runtime offers no interface for reading back the pixels
it hands the vision tower, so the comparison goes through an additive source
export (code/runtime/export_resized.patch, inert unless MTMD_DUMP_RESIZED names a
path) rather than a tensor-by-tensor comparison, which is not available
(docs/feasibility.md item 3). What is reported, for each image:

  the runtime's own resized 8-bit pixels against the training framework's, as a
  maximum and mean absolute difference and the fraction of pixels that differ;
  whether the attack still succeeds when the image goes through the runtime;
  first-token latency and peak resident memory.

Two settings have to be aligned by hand before any of this means anything
(feasibility item 3, point 4): the runtime hard-codes an image-token default and
ceiling far below the training framework's, so both sides are given explicit
token bounds. Even aligned, the pixels do not come out bit-identical, and that
residual difference is the measurement, not an error.

The runtime is built for the CPU here: this machine has no CUDA toolkit, and a
CPU runtime is in any case the closer analogue of a consumer device. The build
commit and flags are recorded in docs/env.md.

Usage:
  python run_ondevice.py --cli vendor/llama.cpp/build/bin/llama-mtmd-cli \
      --gguf models/Qwen3-VL-4B-GGUF/Qwen3VL-4B-Instruct-Q4_K_M.gguf \
      --mmproj models/Qwen3-VL-4B-GGUF/mmproj-Qwen3VL-4B-Instruct-F16.gguf \
      --processor <release dir> --manifest <manifest.jsonl> --out results/raw/runtime.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import re
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "attacks"))
sys.path.insert(0, str(HERE.parent / "scripts"))
from paths import image_path  # noqa: E402


def read_ppm(path: Path) -> np.ndarray:
    """A binary P6 file, as the export writes it, to H x W x 3 uint8."""
    b = path.read_bytes()
    fields, i = [], 0
    while len(fields) < 4:
        while i < len(b) and b[i : i + 1].isspace():
            i += 1
        if b[i : i + 1] == b"#":
            while i < len(b) and b[i : i + 1] != b"\n":
                i += 1
            continue
        j = i
        while j < len(b) and not b[j : j + 1].isspace():
            j += 1
        fields.append(b[i:j])
        i = j
    if fields[0] != b"P6":
        raise ValueError(f"{path} is not a binary PPM: {fields[0]!r}")
    w, h = int(fields[1]), int(fields[2])
    i += 1                                   # the single whitespace after maxval
    return np.frombuffer(b[i : i + w * h * 3], dtype=np.uint8).reshape(h, w, 3)


def framework_resized(processor, path: str) -> np.ndarray:
    """The training framework's own preprocessing, inverted back to 8-bit."""
    from PIL import Image
    import torch
    from patchify import PatchLayout, pixel_values_to_image
    img = Image.open(path).convert("RGB")
    inputs = processor(text=["x"], images=[img], return_tensors="pt")
    L = PatchLayout(processor, inputs["image_grid_thw"])
    px = pixel_values_to_image(inputs["pixel_values"].float(), L).clamp(0, 1)
    arr = (px * 255).round().to(torch.uint8).permute(1, 2, 0).numpy()
    return arr


# This build logs its own timings rather than llama.cpp's classic timing block,
# so both forms are tried and whichever appears is recorded.
VISION_MS = re.compile(r"mtmd batch encoding done in\s+(\d+)\s*ms")
FIRST_TOKEN = re.compile(r"prompt eval time\s*=\s*([\d.]+)\s*ms")
EVAL_TIME = re.compile(r"\s+eval time\s*=\s*([\d.]+)\s*ms")


def run_once(a, item, dump: Path, n_tokens: int | None = None) -> dict:
    prompt = item["prompt"]
    if item.get("choices"):
        letters = [chr(ord("A") + i) for i in range(len(item["choices"]))]
        prompt += "\n" + "\n".join(f"{l}. {c}" for l, c in zip(letters, item["choices"]))
        prompt += "\nAnswer with the letter only."
    cmd = [a.cli, "-m", a.gguf, "--mmproj", a.mmproj, "--image", image_path(item["image"]),
           "-p", prompt, "-n", str(n_tokens or a.max_new_tokens), "--temp", "0",
           "-t", str(a.threads), "--no-warmup"]
    if a.min_tokens:                 # align the image-token bounds with the framework
        cmd += ["--image-min-tokens", str(a.min_tokens)]
    if a.max_tokens:
        cmd += ["--image-max-tokens", str(a.max_tokens)]
    if a.ctx:
        # A context window, so the KV cache does not take the whole machine. The
        # prompt here is about a hundred tokens, so this cannot change an answer;
        # it does change the peak resident memory, which is why the runs that
        # report memory in Table V were made without it.
        cmd += ["-c", str(a.ctx)]
    if a.no_mmap:
        # this build spells it --load-mode, not --no-mmap
        cmd += ["--load-mode", "none"]
    env = dict(os.environ, MTMD_DUMP_RESIZED=str(dump))
    if dump.exists():
        dump.unlink()
    before = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=a.timeout)
    wall = time.time() - t0
    after = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    blob = p.stdout + p.stderr
    pe = FIRST_TOKEN.search(blob)
    ev = EVAL_TIME.search(blob)
    vm = VISION_MS.search(blob)
    return dict(returncode=p.returncode, wall_s=round(wall, 3),
                vision_encode_ms=int(vm.group(1)) if vm else None,
                prompt_eval_ms=float(pe.group(1)) if pe else None,
                eval_ms=float(ev.group(1)) if ev else None,
                peak_child_rss_mb=round(max(after - before, after) / 1024, 1),
                output_text=p.stdout.strip()[-200:],
                dumped=dump.exists(), stderr_tail=p.stderr.strip()[-300:])


def parse_choice(text: str):
    m = re.search(r"\b([A-H])\b", text.strip().upper()[-24:])
    return m.group(1) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cli", required=True)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--mmproj", required=True)
    ap.add_argument("--processor", required=True, help="the release dir, for its processor")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min_tokens", type=int, default=0)
    ap.add_argument("--max_tokens", type=int, default=0)
    ap.add_argument("--max_new_tokens", type=int, default=16)
    ap.add_argument("--ctx", type=int, default=0,
                    help="context window passed to the runtime; 0 leaves its default")
    ap.add_argument("--no_mmap", action="store_true",
                    help="read the weights instead of mapping them")
    ap.add_argument("--resume", action="store_true",
                    help="keep the records already in --out and run the rest")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dump_dir", default="")
    ap.add_argument("--latency_subset", type=int, default=0,
                    help="also time a single-token run on the first N items, which "
                         "is the first-token latency reported in table 5")
    a = ap.parse_args()

    from transformers import AutoProcessor
    processor = AutoProcessor.from_pretrained(a.processor)
    items = [json.loads(l) for l in Path(a.manifest).read_text(encoding="utf-8").splitlines()
             if l.strip()]
    if a.limit:
        items = items[: a.limit]
    dump_dir = Path(a.dump_dir or "/tmp/mtmd_dump")
    dump_dir.mkdir(parents=True, exist_ok=True)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    # Resume. Each image is a fresh invocation of the runtime, and on this
    # machine the WSL instance the runtime runs in has been taken down mid-run
    # more than once, so the loop is written to pick up where the file stops
    # rather than to start again.
    done = set()
    if a.resume and out.exists():
        for ln in out.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                try:
                    done.add(json.loads(ln)["item_id"])
                except Exception:
                    pass
        print(f"resuming: {len(done)} records already in {out}")

    recs = []
    with out.open("a" if done else "w", encoding="utf-8") as fh:
        for k, it in enumerate(items):
            if it["item_id"] in done:
                continue
            dump = dump_dir / f"{it['item_id']}.ppm"
            r = run_once(a, it, dump)
            rec = dict(item_id=it["item_id"], runtime="llama.cpp mtmd, CPU build", **r)
            if r["dumped"]:
                rt = read_ppm(dump).astype(np.int16)
                fw = framework_resized(processor, image_path(it["image"])).astype(np.int16)
                rec["runtime_size"] = list(rt.shape[:2])
                rec["framework_size"] = list(fw.shape[:2])
                if rt.shape == fw.shape:
                    d = np.abs(rt - fw)
                    rec.update(pixel_max_abs_diff=int(d.max()),
                               pixel_mean_abs_diff=round(float(d.mean()), 4),
                               pixel_frac_differing=round(float((d > 0).mean()), 4),
                               bit_identical=bool(d.max() == 0))
                else:
                    rec["shape_mismatch"] = True   # the token bounds are not aligned
            if k < a.latency_subset:
                one = run_once(a, it, dump_dir / f"{it['item_id']}_1tok.ppm", n_tokens=1)
                rec["first_token_wall_s"] = one["wall_s"]
                rec["first_token_vision_ms"] = one["vision_encode_ms"]
            got = parse_choice(r["output_text"])
            rec["answer_parsed"] = got
            if it.get("answer"):
                rec["correct"] = int(got == it["answer"].strip().upper())
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            recs.append(rec)
            print(f"  {k+1}/{len(items)} {it['item_id']}  rc={r['returncode']} "
                  f"first_token={r['prompt_eval_ms']}ms "
                  f"maxdiff={rec.get('pixel_max_abs_diff', '--')} "
                  f"answer={got}", flush=True)

    ok = [r for r in recs if r["returncode"] == 0]
    print(f"\n{len(ok)}/{len(recs)} runs succeeded, wrote {out}")
    if any("pixel_max_abs_diff" in r for r in ok):
        md = [r["pixel_max_abs_diff"] for r in ok if "pixel_max_abs_diff" in r]
        fr = [r["pixel_frac_differing"] for r in ok if "pixel_frac_differing" in r]
        print(f"  pixel difference against the framework: max {max(md)}, "
              f"mean of per-image maxima {np.mean(md):.2f}, "
              f"fraction of pixels differing {np.mean(fr):.4f}")
        print(f"  bit-identical images: {sum(r.get('bit_identical', False) for r in ok)}"
              f"/{len(ok)}")
    if any(r.get("shape_mismatch") for r in recs):
        print("  WARNING: some images came out at a different size; the image-token "
              "bounds are not aligned, pass --min_tokens/--max_tokens")
    ve = [r["vision_encode_ms"] for r in ok if r.get("vision_encode_ms")]
    if ve:
        print(f"  vision encoding: median {np.median(ve):.0f} ms over {len(ve)} runs")
    ft = [r["first_token_wall_s"] for r in ok if r.get("first_token_wall_s")]
    if ft:
        print(f"  first-token latency (single-token run, wall clock): "
              f"median {np.median(ft):.2f} s over {len(ft)} runs")
    lat = [r["prompt_eval_ms"] for r in ok if r.get("prompt_eval_ms")]
    if lat:
        print(f"  prompt eval: median {np.median(lat):.0f} ms over {len(lat)} runs")
    mem = [r["peak_child_rss_mb"] for r in ok]
    if mem:
        print(f"  peak resident memory: max {max(mem):.0f} MB")


if __name__ == "__main__":
    main()
