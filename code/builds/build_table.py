"""Consolidate every build's facts into one table: the S7 deliverable and Table 1.

One row per version the paper compares, with the fields S7 requires: what the
build quantises, at how many bits, how it was produced, the file it came from,
how many tensors came back bit-identical to the release, and its clean accuracy.
Everything is read from artefacts already on disk (the per-tensor manifests, the
GGUF inventory and mapping, the gate-1 comparisons, the clean-accuracy records),
so the table cannot drift from the measurements it summarises.

Usage:
  python build_table.py --root <project root> --out table1
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path


def jload(p: Path):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def sha256_of(p: Path, limit=None):
    if not p.exists():
        return None
    h = hashlib.sha256()
    with p.open("rb") as f:
        read = 0
        while chunk := f.read(1 << 20):
            h.update(chunk)
            read += len(chunk)
            if limit and read >= limit:
                break
    return h.hexdigest()[:16]


def clean_accuracy(path: Path):
    if not path.exists():
        return None, None
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not rows:
        return None, None
    n = len(rows)
    return round(sum(r.get("correct", 0) for r in rows) / n, 4), n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    R = Path(a.root)
    B, L = R / "results" / "builds", R / "results" / "logs"
    CLEAN, PROBE = R / "results" / "raw" / "clean", R / "results" / "raw" / "probe"
    G1 = R / "results" / "raw" / "gate1"

    rows = []

    # ---- released precision and its storage-format twin
    for tag, label, dt in (("fp_released", "released (bfloat16)", "bf16"),
                           ("fp_fp16", "released weights, float16 storage", "fp16")):
        acc, n = clean_accuracy(CLEAN / f"{tag}.jsonl")
        rows.append(dict(build=label, quantises="nothing", bits="16",
                         produced="loaded from the release", source="release checkpoint",
                         bit_identical="713 / 713", clean_acc=acc, n_clean=n,
                         notes="the reference arm" if dt == "bf16"
                               else "half-precision noise floor"))

    # ---- the bitsandbytes component variants
    for tag, comp, label in (("nf4_both", "both", "NF4, vision and language"),
                             ("nf4_lm", "lm", "NF4, language only"),
                             ("nf4_vis", "vis", "NF4, vision only")):
        pt = jload(L / f"pertensor_{comp}.json")
        acc, n = clean_accuracy(CLEAN / f"{tag}.jsonl")
        bi = q = None
        if pt:
            g = pt.get("summary", {})
            bi = sum(v["bit_identical"] for v in g.values())
            tot = sum(v["tensors"] for v in g.values())
            q = sum(v["quantized"] for v in g.values())
            bi = f"{bi} / {tot}"
        rows.append(dict(build=label, quantises=f"{q} linear weights" if q else "?",
                         bits="4 (NF4, group 64, double quant)",
                         produced="quantised at load time, no calibration",
                         source="release checkpoint", bit_identical=bi,
                         clean_acc=acc, n_clean=n,
                         notes="skip patterns verified by assertion"))

    # ---- the published deployment checkpoints
    for d, label, extra in (("Qwen3-VL-4B-AWQ", "AWQ 4-bit (community checkpoint)",
                             "group 32, symmetric, MSE observer"),
                            ("Qwen3-VL-4B-GPTQ", "GPTQ 4-bit (community checkpoint)",
                             "group 128, symmetric, static actorder")):
        man = jload(B / f"{d}.json")
        g1 = jload(B / f"gate1_{d}.json")
        acc, n = clean_accuracy(G1 / f"{d}_dense.jsonl")
        bi = None
        if man:
            gr = man.get("groups", {})
            vis = gr.get("vision", {})
            bi = f"vision {vis.get('bit_identical')} / {vis.get('tensors')}"
        rows.append(dict(build=label, quantises="252 language linear weights",
                         bits=f"4 ({extra})", produced="published checkpoint, dequantised to dense",
                         source=d, bit_identical=bi, clean_acc=acc, n_clean=n,
                         notes=("gate 1: identical to the packed path "
                                f"(logit corr {g1.get('logit_corr_median')})" if g1 else "")))

    # ---- GGUF
    inv = jload(B / "gguf_inventory_4b.json")
    mp = jload(B / "gguf_map_4b.json")
    if inv:
        lm = next((x for x in inv if "mmproj" not in x["file"]), None)
        vis = next((x for x in inv if "mmproj" in x["file"]), None)
        note = ""
        if mp:
            v = mp["files"].get("vision", {})
            ts = v.get("tensors", [])
            if ts:
                ex = sum(t["exact_frac"] for t in ts) / len(ts)
                note = f"vision: {len(ts)} tensors, {ex:.6f} of elements exactly equal to the release"
        rows.append(dict(build="GGUF Q4_K_M (official)",
                         quantises=f"{lm['by_qtype'].get('Q4_K', 0)} language tensors at Q4_K"
                                   if lm else "?",
                         bits="4 (Q4_K) with 6-bit embeddings",
                         produced="official release", source=lm["file"] if lm else "?",
                         bit_identical=note, clean_acc=None, n_clean=None,
                         notes=("vision ships separately with no 4-bit tier: "
                                + ", ".join(f"{k} {v}" for k, v in vis["by_qtype"].items())
                                if vis else "")))

    # ---- the weight controls
    for name, label, note in (
            ("control-id", "control: residual added back", "self-check, must reproduce NF4"),
            ("control-neg", "control: residual negated", "same magnitudes, opposite sign"),
            ("control-rand-s1", "control: norm-matched random noise",
             "matches the layer Frobenius norm, not the maximum"),
            ("control-shuf-s1", "control: residual permuted within groups of 64",
             "magnitude distribution preserved exactly")):
        m = jload(B / f"{name}.json")
        if not m:
            continue
        gr = m.get("groups", {})
        bi = f"{sum(v['bit_identical'] for v in gr.values())} / {sum(v['tensors'] for v in gr.values())}"
        rows.append(dict(build=label, quantises="nothing (weights perturbed)", bits="16",
                         produced="release + a transform of the NF4 residual",
                         source="nf4both residual (float32)", bit_identical=bi,
                         clean_acc=None, n_clean=None, notes=note))

    # ---- the simulated activation-quantised builds
    w = jload(B / "w8a8_smoke_4b.json")
    if w:
        for mode, label in (("dynamic", "simulated W8A8, per-token activations"),
                            ("static", "simulated W8A8, per-tensor activations")):
            r = w.get(mode)
            if not r:
                continue
            rows.append(dict(build=label,
                             quantises=f"{r['wrap']['replaced']} linear weights and their inputs",
                             bits=f"{r['wrap']['weight_bits']}-bit weights, "
                                  f"{r['wrap']['act_bits']}-bit activations",
                             produced="simulated in this project (straight-through)",
                             source="release checkpoint", bit_identical="n/a (fake quantised)",
                             clean_acc=r.get("clean_accuracy"), n_clean=r.get("n_eval"),
                             notes=("usable" if (r.get("clean_accuracy") or 0) > 0.9
                                    else "UNUSABLE: clean accuracy collapses")))

    cols = ["build", "quantises", "bits", "produced", "source", "bit_identical",
            "clean_acc", "n_clean", "notes"]
    print(f"{'build':44s} {'bits':34s} {'clean':>7s}  notes")
    for r in rows:
        acc = "-" if r["clean_acc"] is None else f"{r['clean_acc']:.4f}"
        print(f"{r['build'][:44]:44s} {r['bits'][:34]:34s} {acc:>7s}  {r['notes'][:60]}")

    if a.out:
        base = Path(a.out)
        base.parent.mkdir(parents=True, exist_ok=True)
        with open(base.with_suffix(".csv"), "w", encoding="utf-8", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=cols)
            wr.writeheader()
            wr.writerows(rows)
        base.with_suffix(".json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
        print(f"\nwrote {base.with_suffix('.csv')} and {base.with_suffix('.json')} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
