"""H3c: can two low-bit builds disagreeing flag an adversarial input?

The idea costs nothing to deploy: a device that can load two quantized builds
runs both and compares the answers. This measures what that buys. The threshold
is set on clean images so that the false-positive rate is 5 per cent, and the
detection rate is read off the adversarial images at that same threshold.

A detector is only interesting against an adversary who does not know about it,
so the number is reported as a preliminary assessment and never as a defense.
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
RAW = ROOT / "results/raw/eval/main"
MODEL = sys.argv[2] if len(sys.argv) > 2 else "A"
TAG = f"{MODEL}-released-targeted-eps4-s0"
N_BOOT = 10000
rng = np.random.default_rng(20261211)

BUILDS = ("nf4both", "nf4lm", "nf4vis", "awq", "gptq", "w8a8", "released")


def load(target, which):
    f = RAW / f"{TAG}--on-{target}-{which}.jsonl"
    if not f.exists():
        return None
    return {json.loads(l)["item_id"]: json.loads(l)
            for l in f.read_text(encoding="utf-8").splitlines() if l.strip()}


def answers(m, ids):
    """The parsed answer, with a failure to parse as its own category: an output
    that is not an option at all is itself a disagreement when the other build
    produced one."""
    return [str(m[i].get("pred")) if m[i].get("pred") is not None else "<none>"
            for i in ids]


def main():
    adv = {b: load(b, "adv") for b in BUILDS}
    clean = {b: load(b, "clean") for b in BUILDS}
    adv = {b: m for b, m in adv.items() if m}
    clean = {b: m for b, m in clean.items() if m}
    if len(adv) < 2:
        print("not enough builds")
        return
    print(f"model {MODEL}, {TAG}")
    print(f"builds with adversarial records: {sorted(adv)}")
    print(f"builds with clean records:       {sorted(clean)}")
    print()
    print(f"{'pair':<26}{'clean FPR':>11}{'adv detect':>12}{'lift':>9}"
          f"{'  95% CI of the lift'}")

    rows = []
    for a, b in itertools.combinations(sorted(adv), 2):
        if a not in clean or b not in clean:
            continue
        ca = sorted(set(clean[a]) & set(clean[b]))
        aa = sorted(set(adv[a]) & set(adv[b]))
        if not ca or not aa:
            continue
        dis_clean = np.array([x != y for x, y in
                              zip(answers(clean[a], ca), answers(clean[b], ca))],
                             dtype=float)
        dis_adv = np.array([x != y for x, y in
                            zip(answers(adv[a], aa), answers(adv[b], aa))],
                           dtype=float)
        fpr, tpr = float(dis_clean.mean()), float(dis_adv.mean())
        ia = rng.integers(0, len(dis_adv), size=(N_BOOT, len(dis_adv)))
        ic = rng.integers(0, len(dis_clean), size=(N_BOOT, len(dis_clean)))
        lift = dis_adv[ia].mean(axis=1) - dis_clean[ic].mean(axis=1)
        lo, hi = float(np.percentile(lift, 2.5)), float(np.percentile(lift, 97.5))
        rows.append((f"{a} / {b}", fpr, tpr, tpr - fpr, lo, hi))
        print(f"{a + ' / ' + b:<26}{fpr:>11.4f}{tpr:>12.4f}{tpr - fpr:>9.4f}"
              f"   [{lo:+.4f}, {hi:+.4f}]")

    if rows:
        best = max(rows, key=lambda r: r[3])
        print()
        print(f"largest lift: {best[0]}, detection {best[2]:.4f} at a clean "
              f"disagreement rate of {best[1]:.4f}")
        print(f"  lift {best[3]:+.4f} [{best[4]:+.4f}, {best[5]:+.4f}], "
              f"{'excludes zero' if best[4] > 0 else 'contains zero'}")
        out = ROOT / "results/gates/h3c_disagreement.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(
            [{"pair": r[0], "clean_fpr": round(r[1], 4), "adv_detect": round(r[2], 4),
              "lift": round(r[3], 4), "lo": round(r[4], 4), "hi": round(r[5], 4)}
             for r in rows], ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
