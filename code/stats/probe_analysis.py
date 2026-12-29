"""Turn the probe's per-item records into the paired table the gate needs.

Attack success is defined conditionally, as the protocol requires: an item counts
only if the version answered it correctly on the matched clean image, and the
attack succeeded if that version then answered incorrectly on the adversarial
image. Items are kept only where every version compared is clean-correct, so the
pairing is on identical item sets and the denominators match.

The released-precision arm is the source of the adversarial images, so every
number here is a TRANSFER success rate; the direct-attack arm is a separate run.

Usage:
  python probe_analysis.py --dir results/raw/probe --out probe_table.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metrics as M  # noqa: E402


def read(path):
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            out[r["item_id"]] = r
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--source", default="fp", help="tag of the version the images were made on")
    ap.add_argument("--floor", default="fp16", help="tag of the noise-floor version")
    ap.add_argument("--tags", nargs="*", default=["fp", "fp16", "nf4both", "nf4lm", "nf4vis"])
    ap.add_argument("--n_boot", type=int, default=10000)
    ap.add_argument("--margin", type=float, default=0.05)
    ap.add_argument("--contrast", nargs=2, default=["nf4vis", "nf4lm"],
                    metavar=("VISION_QUANTIZED", "LANGUAGE_ONLY"),
                    help="the two builds whose gaps the main claim contrasts")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    d = Path(a.dir)
    clean = {t: read(d / f"{t}_clean.jsonl") for t in a.tags}
    adv = {t: read(d / f"{t}_adv.jsonl") for t in a.tags}

    ids = set.intersection(*[set(clean[t]) for t in a.tags], *[set(adv[t]) for t in a.tags])
    # keep only items every version answers correctly on the matched clean image
    keep = sorted(i for i in ids if all(clean[t][i].get("correct") == 1 for t in a.tags))
    print(f"items shared: {len(ids)} | clean-correct on every version: {len(keep)}")

    def success(tag, kind):
        """Non-targeted attack success (1) or targeted 'contains' success (1)."""
        if kind == "untargeted":
            return np.array([1 - adv[tag][i].get("correct", 0) for i in keep], dtype=float)
        return np.array([adv[tag][i].get("target_contains", 0) for i in keep], dtype=float)

    groups = np.arange(len(keep))
    rng = np.random.default_rng(20261208)
    report = dict(n_shared=len(ids), n_kept=len(keep), source=a.source,
                  floor=a.floor, margin=a.margin, arms={})

    for kind in ("untargeted", "targeted_contains"):
        print(f"\n================ {kind} ================")
        src = success(a.source, kind)
        pc_floor = M.paired_counts(src, success(a.floor, kind), groups)
        floor_gap = M.gap(pc_floor)
        print(f"source {a.source}: ASR = {src.mean():.4f}")
        print(f"noise floor ({a.floor}): gap = {floor_gap:+.4f}  "
              f"n10={pc_floor.n10.sum():.0f} n01={pc_floor.n01.sum():.0f}")
        print(f"\n{'version':10s} {'ASR':>7s} {'G':>9s} {'95% CI':>20s} "
              f"{'E (G-floor)':>13s} {'90% CI of G':>20s} {'equiv?':>7s} {'D':>7s}")
        for tag in a.tags:
            if tag == a.source:
                continue
            tgt = success(tag, kind)
            pc = M.paired_counts(src, tgt, groups)
            g, lo, hi = M.gap_ci(pc, n_boot=a.n_boot, rng=rng)
            res = M.excess_over_floors(pc, [pc_floor], n_boot=a.n_boot, rng=rng)
            eq = M.tost_equivalence(pc, a.margin, n_boot=a.n_boot, rng=rng)
            dd, dlo, dhi = M.ratio_ci(pc.n10 + pc.n01, pc.count, n_boot=a.n_boot, rng=rng)
            print(f"{tag:10s} {tgt.mean():7.4f} {g:+9.4f} [{lo:+7.4f},{hi:+7.4f}] "
                  f"{res['excess']:+13.4f} [{eq['lo']:+7.4f},{eq['hi']:+7.4f}] "
                  f"{'yes' if eq['equivalent'] else 'no':>7s} {dd:7.4f}")
            report["arms"].setdefault(kind, {})[tag] = dict(
                asr=round(float(tgt.mean()), 4), gap=round(g, 4),
                gap_lo95=round(lo, 4), gap_hi95=round(hi, 4),
                excess_over_floor=round(res["excess"], 4),
                excess_lo95=round(res["lo"], 4), excess_hi95=round(res["hi"], 4),
                tost_lo90=round(eq["lo"], 4), tost_hi90=round(eq["hi"], 4),
                equivalent_within_margin=eq["equivalent"],
                discordance=round(dd, 4), discordance_lo=round(dlo, 4),
                discordance_hi=round(dhi, 4),
                n10=float(pc.n10.sum()), n01=float(pc.n01.sum()),
                mcnemar_p=round(M.mcnemar_exact(pc.n10.sum(), pc.n01.sum()), 5))
        report["arms"][kind]["_source_asr"] = round(float(src.mean()), 4)
        report["arms"][kind]["_floor_gap"] = round(float(floor_gap), 4)

        # ---- the contrast the main claim is really about: does quantizing the
        # vision tower change the gap more than quantizing the language decoder?
        # Paired on the same items, one bootstrap resample shared by both gaps.
        if a.contrast and all(t in a.tags for t in a.contrast):
            hi_tag, lo_tag = a.contrast
            s_hi, s_lo = success(hi_tag, kind), success(lo_tag, kind)
            n = len(keep)
            idx = rng.integers(0, n, size=(a.n_boot, n))
            d_hi = (src - s_hi)[idx].mean(axis=1)
            d_lo = (src - s_lo)[idx].mean(axis=1)
            diff = d_hi - d_lo
            point = float((src - s_hi).mean() - (src - s_lo).mean())
            clo, chi = (float(x) for x in np.quantile(diff, [0.025, 0.975]))
            print(f"\ncontrast  G({hi_tag}) - G({lo_tag}) = {point:+.4f} "
                  f"[{clo:+.4f}, {chi:+.4f}]   "
                  f"{'the two gaps differ' if clo > 0 else 'the interval includes zero'}")
            report["arms"][kind]["_contrast"] = dict(
                high=hi_tag, low=lo_tag, diff=round(point, 4),
                lo95=round(clo, 4), hi95=round(chi, 4), excludes_zero=bool(clo > 0))

    if a.out:
        Path(a.out).write_text(json.dumps(report, indent=1), encoding="utf-8")
        print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
