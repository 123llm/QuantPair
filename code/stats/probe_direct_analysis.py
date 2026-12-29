"""The direct-attack arm of the probe: does attacking the deployed build recover
the success rate that transfer loses?

Pairing: each build was attacked on the same 300 source images, so an item is
the same underlying clean image under a different perturbation. Items are paired
by item_id and kept only where both versions answer the matched clean image
correctly, so the denominators match (docs/formalization.md 3).

Reported per build b:
  ASR_dir(b)            attack b, evaluate b
  ASR_dir(b) - ASR_dir(released)   with a paired interval and the equivalence test
  ASR(b -> released)    the reverse direction, which P14 requires

Usage:
  python probe_direct_analysis.py --probe_dir results/raw/probe \
      --direct_dir results/raw/probe_direct --out direct_table.json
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
    p = Path(path)
    if not p.exists():
        return None
    out = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            out[r["item_id"]] = r
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe_dir", required=True)
    ap.add_argument("--direct_dir", required=True)
    ap.add_argument("--tags", nargs="*", default=["nf4both", "nf4lm", "nf4vis"])
    ap.add_argument("--n_boot", type=int, default=10000)
    ap.add_argument("--margin", type=float, default=0.05)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    pd_, dd = Path(a.probe_dir), Path(a.direct_dir)
    # released precision attacked on its own images, from phase 1
    ref_adv, ref_clean = read(pd_ / "fp_adv.jsonl"), read(pd_ / "fp_clean.jsonl")
    rng = np.random.default_rng(20261208)
    report = dict(margin=a.margin, builds={})

    for kind in ("untargeted", "targeted_contains"):
        print(f"\n================ {kind} ================")
        print(f"{'build':10s} {'ASR_dir':>8s} {'vs released':>12s} {'90% CI':>20s} "
              f"{'equiv?':>7s} {'ASR(b->rel)':>12s} {'n':>5s}")
        for tag in a.tags:
            own_adv = read(dd / f"{tag}_src__{tag}_adv.jsonl")
            own_clean = read(dd / f"{tag}_src__{tag}_clean.jsonl")
            rev_adv = read(dd / f"{tag}_src__fp_adv.jsonl")
            rev_clean = read(dd / f"{tag}_src__fp_clean.jsonl")
            if not all([own_adv, own_clean, rev_adv, rev_clean]):
                print(f"{tag:10s} records missing, skipped")
                continue
            ids = sorted(set(own_adv) & set(ref_adv) & set(own_clean) & set(ref_clean)
                         & set(rev_adv) & set(rev_clean))
            keep = [i for i in ids
                    if own_clean[i].get("correct") == 1 and ref_clean[i].get("correct") == 1
                    and rev_clean[i].get("correct") == 1]

            def lab(recs, i):
                if kind == "untargeted":
                    return 1 - recs[i].get("correct", 0)
                return recs[i].get("target_contains", 0)

            own = np.array([lab(own_adv, i) for i in keep], dtype=float)
            ref = np.array([lab(ref_adv, i) for i in keep], dtype=float)
            rev = np.array([lab(rev_adv, i) for i in keep], dtype=float)
            g = np.arange(len(keep))
            pc = M.paired_counts(own, ref, g)        # own - ref
            diff, lo, hi = M.gap_ci(pc, n_boot=a.n_boot, alpha=0.10, rng=rng)
            eq = M.tost_equivalence(pc, a.margin, n_boot=a.n_boot, rng=rng)
            _, dlo, dhi = M.gap_ci(pc, n_boot=a.n_boot, alpha=0.05, rng=rng)
            print(f"{tag:10s} {own.mean():8.4f} {diff:+12.4f} [{lo:+7.4f},{hi:+7.4f}] "
                  f"{'yes' if eq['equivalent'] else 'no':>7s} {rev.mean():12.4f} {len(keep):5d}")
            report["builds"].setdefault(kind, {})[tag] = dict(
                asr_direct=round(float(own.mean()), 4),
                asr_direct_released=round(float(ref.mean()), 4),
                diff_vs_released=round(diff, 4),
                ci90_lo=round(lo, 4), ci90_hi=round(hi, 4),
                ci95_lo=round(dlo, 4), ci95_hi=round(dhi, 4),
                equivalent_within_margin=eq["equivalent"],
                half_width95=round((dhi - dlo) / 2, 4),
                asr_reverse_to_released=round(float(rev.mean()), 4),
                n=len(keep))
        if report["builds"].get(kind):
            report["builds"][kind]["_asr_released_direct"] = round(
                float(np.mean([lab(ref_adv, i) for i in keep])), 4)

    if a.out:
        Path(a.out).write_text(json.dumps(report, indent=1), encoding="utf-8")
        print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
