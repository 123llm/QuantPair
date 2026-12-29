"""The adaptive arm, and the cross-GPU floor that licenses reporting it.

The attack was produced on the workstation's RTX 4080 and evaluated on the lab's
A100, because the 4080 is shared with a desktop that held 10 GB of its 16 GB and
the evaluation could not be made to run there. That is a departure from the
standing rule that one model's records share one kind of GPU, so it is not
assumed to be harmless: the naive arm's cells were re-run on the A100 over the
same 100 images, and the agreement with their RTX 4080 records is reported as
nu_hw before any comparison is drawn.

Two things come out:
  nu_hw     per build, how often the two cards disagree on the same image
  table 7   the adaptive attack against the naive one, both measured on the A100

Usage:
  python adaptive_arm.py --a100 results/raw/eval/a100_slim \
      --main results/raw/eval/main --tables tables \
      --out results/revision/adaptive_arm.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import metrics as M  # noqa: E402
import make_outputs as MO  # noqa: E402

READOUT = "task_error"
BUILDS = ["released", "nf4vis", "nf4both", "nf4lm"]


def rows(p: Path) -> dict:
    return {r["item_id"]: r
            for r in (json.loads(l) for l in
                      p.read_text(encoding="utf-8").splitlines() if l.strip())}


def succ(rec) -> int:
    return MO.success_of(rec, READOUT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a100", default="results/raw/eval/a100_slim")
    ap.add_argument("--main", default="results/raw/eval/main")
    ap.add_argument("--tables", default="tables")
    ap.add_argument("--out", default="results/revision/adaptive_arm.json")
    ap.add_argument("--n_boot", type=int, default=10000)
    a = ap.parse_args()
    A, Mn = Path(a.a100), Path(a.main)

    out = {"nu_hw": {}, "table": []}

    # ---- the cross-GPU floor: the same images, the same build, two cards
    for b in BUILDS:
        f_a100 = A / f"B-released100-targeted-eps4-s0--on-{b}-adv.jsonl"
        f_4080 = Mn / f"B-released-targeted-eps4-s0--on-{b}-adv.jsonl"
        if not (f_a100.exists() and f_4080.exists()):
            continue
        ra, rb = rows(f_a100), rows(f_4080)
        ids = sorted(set(ra) & set(rb))
        same_text = sum(ra[i].get("output_text") == rb[i].get("output_text") for i in ids)
        sa = np.array([succ(ra[i]) for i in ids], dtype=float)
        sb = np.array([succ(rb[i]) for i in ids], dtype=float)
        d = M.ratio_ci(sa - sb, np.ones_like(sa), n_boot=a.n_boot)
        out["nu_hw"][b] = dict(n=len(ids), identical_text=int(same_text),
                               label_disagreements=int((sa != sb).sum()),
                               asr_a100=float(sa.mean()), asr_4080=float(sb.mean()),
                               diff=[round(x, 4) for x in d])
        print(f"nu_hw {b:9s} n={len(ids)} identical text {same_text}/{len(ids)} "
              f"label disagreements {(sa != sb).sum()} "
              f"ASR {sa.mean():.3f} (A100) vs {sb.mean():.3f} (4080) "
              f"diff {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]")

    # ---- the adaptive arm against the naive one, both on the A100
    src_ens = rows(A / "B-ens2-targeted-eps4-s0--on-released-adv.jsonl")
    src_nai = rows(A / "B-released100-targeted-eps4-s0--on-released-adv.jsonl")
    for b in BUILDS:
        fe = A / f"B-ens2-targeted-eps4-s0--on-{b}-adv.jsonl"
        fn = A / f"B-released100-targeted-eps4-s0--on-{b}-adv.jsonl"
        if not (fe.exists() and fn.exists()):
            continue
        re_, rn = rows(fe), rows(fn)
        ids = sorted(set(re_) & set(rn) & set(src_ens) & set(src_nai))
        e = np.array([succ(re_[i]) for i in ids], dtype=float)
        n = np.array([succ(rn[i]) for i in ids], dtype=float)
        # each arm's own gap: its success on the released build minus on build b
        ge = np.array([succ(src_ens[i]) for i in ids], dtype=float) - e
        gn = np.array([succ(src_nai[i]) for i in ids], dtype=float) - n
        row = dict(build=b, n=len(ids),
                   asr_naive=float(n.mean()), asr_adaptive=float(e.mean()),
                   gap_naive=[round(x, 4) for x in
                              M.ratio_ci(gn, np.ones_like(gn), n_boot=a.n_boot)],
                   gap_adaptive=[round(x, 4) for x in
                                 M.ratio_ci(ge, np.ones_like(ge), n_boot=a.n_boot)],
                   adaptive_minus_naive=[round(x, 4) for x in
                                         M.ratio_ci(e - n, np.ones_like(e), n_boot=a.n_boot)])
        out["table"].append(row)
        print(f"{b:9s} n={len(ids)} naive {n.mean():.3f} adaptive {e.mean():.3f} "
              f"diff {row['adaptive_minus_naive'][0]:+.3f} "
              f"[{row['adaptive_minus_naive'][1]:+.3f}, {row['adaptive_minus_naive'][2]:+.3f}] "
              f"| gap naive {row['gap_naive'][0]:+.3f} adaptive {row['gap_adaptive'][0]:+.3f}")

    # the table the paper prints
    rows_tex = []
    for r in out["table"]:
        f = out["nu_hw"].get(r["build"], {})
        rows_tex.append([MO.PRETTY.get(r["build"], r["build"]),
                         f"{r['asr_naive']:.3f}", f"{r['asr_adaptive']:.3f}",
                         MO.ci(tuple(r["adaptive_minus_naive"])),
                         (f"{f['diff'][0]:+.3f}" if f else "--"),
                         (f"{f['label_disagreements']}/{f['n']}" if f else "--")])
    MO.tex_table(
        Path(a.tables) / "table7_ensemble_B.tex",
        "An Adversary Who Expects the Image Pathway to Be Disturbed\\\\"
        "Model B, targeted, task error readout, 4/255, the same 100 images. The "
        "adaptive attack averages its loss over the released weights and one copy "
        "whose vision tower carries norm-matched noise at $\\rho = 0.036$; it is "
        "given no deployment build and no quantizer. Both arms are evaluated on "
        "the same A100, and the last two columns are the same naive cells "
        "measured on the RTX 4080 of the main run",
        "l" + "r" * 5,
        ["evaluated on", "naive", "adaptive", "adaptive $-$ naive",
         "$\\nu_{\\mathrm{hw}}$", "items"],
        rows_tex, "tab:ensemble-B", True)

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
