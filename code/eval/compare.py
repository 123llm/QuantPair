"""Compare two versions' records and report the paired quantities.

Reads two JSONL files written by run_version.py and reports, for the items they
share (docs/formalization.md 3):

  exact-match agreement on the generated text   (the strictest criterion)
  task-level agreement and the paired table     (the main criterion)
  G, A, D with image-level bootstrap intervals
  first-token logit correlation                 (gate 1 of docs/protocol.md 7)

With --floor one or more extra pairs are given as noise-floor controls and the
excess E = G - max(floors) is reported with a joint bootstrap.

Usage:
  python compare.py --src a.jsonl --tgt b.jsonl [--floor c.jsonl d.jsonl] [--out cmp.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stats"))
import metrics as M  # noqa: E402


def read(path):
    recs = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            recs[r["item_id"]] = r
    return recs


def label(rec):
    """Task-level success label; None when the manifest gave no answer."""
    return rec.get("correct")


def paired(src, tgt, ids):
    a = np.array([label(src[i]) for i in ids], dtype=float)
    b = np.array([label(tgt[i]) for i in ids], dtype=float)
    return M.paired_counts(a, b, np.arange(len(ids)))


def logit_corr(src, tgt, ids):
    cs = []
    for i in ids:
        x, y = src[i].get("logit_probe"), tgt[i].get("logit_probe")
        if not x or not y or len(x) != len(y):
            continue
        x, y = np.array(x), np.array(y)
        if x.std() == 0 or y.std() == 0:
            continue
        cs.append(float(np.corrcoef(x, y)[0, 1]))
    return cs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--tgt", required=True)
    ap.add_argument("--floor", nargs="*", default=[],
                    help="pairs of files src,tgt for each noise-floor control")
    ap.add_argument("--out", default="")
    ap.add_argument("--n_boot", type=int, default=10000)
    a = ap.parse_args()

    src, tgt = read(a.src), read(a.tgt)
    ids = sorted(set(src) & set(tgt))
    if not ids:
        sys.exit("the two files share no item_id")
    print(f"src={Path(a.src).name} tgt={Path(a.tgt).name} shared items={len(ids)}")
    print(f"  src: variant={src[ids[0]]['variant']} dtype={src[ids[0]]['dtype']} gpu={src[ids[0]]['gpu']}")
    print(f"  tgt: variant={tgt[ids[0]]['variant']} dtype={tgt[ids[0]]['dtype']} gpu={tgt[ids[0]]['gpu']}")

    rep: dict = dict(src=str(a.src), tgt=str(a.tgt), n_items=len(ids))

    exact = np.mean([src[i]["output_text"] == tgt[i]["output_text"] for i in ids])
    first = np.mean([src[i].get("first_token_id") == tgt[i].get("first_token_id") for i in ids])
    rep["exact_text_agreement"] = round(float(exact), 4)
    rep["first_token_agreement"] = round(float(first), 4)
    print(f"\nexact text agreement   {exact:7.3f}")
    print(f"first-token agreement  {first:7.3f}")

    cs = logit_corr(src, tgt, ids)
    if cs:
        rep["logit_corr_median"] = round(float(np.median(cs)), 6)
        rep["logit_corr_min"] = round(float(np.min(cs)), 6)
        print(f"first-token logit correlation: median {np.median(cs):.6f}, min {np.min(cs):.6f}")

    if label(src[ids[0]]) is None:
        print("\nno task labels in the manifest: paired statistics skipped")
    else:
        pc = paired(src, tgt, ids)
        n10, n01 = M.discordance(pc)
        rng = np.random.default_rng(20261207)
        g, lo, hi = M.gap_ci(pc, n_boot=a.n_boot, rng=rng)
        d_point, d_lo, d_hi = M.ratio_ci(pc.n10 + pc.n01, pc.count, n_boot=a.n_boot, rng=rng)
        rep.update(asr_src=round(M.asr(pc, "src"), 4), asr_tgt=round(M.asr(pc, "tgt"), 4),
                   n10=n10, n01=n01,
                   gap=round(g, 4), gap_lo=round(lo, 4), gap_hi=round(hi, 4),
                   discordance=round(d_point, 4), discordance_lo=round(d_lo, 4),
                   discordance_hi=round(d_hi, 4),
                   mcnemar_p=round(M.mcnemar_exact(n10, n01), 5),
                   transfer_rate=round(M.transfer_rate(pc), 4),
                   transfer_rate_denominator=float(pc.s_src.sum()))
        print(f"\ntask-level: src {rep['asr_src']:.3f}  tgt {rep['asr_tgt']:.3f}")
        print(f"  gap G            {g:+.4f}  [{lo:+.4f}, {hi:+.4f}]")
        print(f"  discordance D     {d_point:.4f}  [{d_lo:.4f}, {d_hi:.4f}]   n10={n10:.0f} n01={n01:.0f}")
        print(f"  McNemar exact p   {rep['mcnemar_p']:.5f}")

        floors = []
        for spec in a.floor:
            fs, ft = spec.split(",")
            fsrc, ftgt = read(fs), read(ft)
            fids = [i for i in ids if i in fsrc and i in ftgt]
            if len(fids) != len(ids):
                print(f"  floor {Path(fs).name},{Path(ft).name}: only {len(fids)}/{len(ids)} items, skipped")
                continue
            floors.append(paired(fsrc, ftgt, ids))
        if floors:
            res = M.excess_over_floors(pc, floors, n_boot=a.n_boot,
                                       rng=np.random.default_rng(20261208))
            rep["excess"] = {k: (round(v, 4) if isinstance(v, float) else v)
                             for k, v in res.items() if k != "floors"}
            rep["excess"]["floors"] = [round(x, 4) for x in res["floors"]]
            print(f"\n  floors            {rep['excess']['floors']}")
            print(f"  excess E          {res['excess']:+.4f}  [{res['lo']:+.4f}, {res['hi']:+.4f}]")

    if a.out:
        Path(a.out).write_text(json.dumps(rep, indent=1), encoding="utf-8")
        print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
