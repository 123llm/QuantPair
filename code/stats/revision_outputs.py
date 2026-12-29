"""The outputs the revision adds, from the same records as make_outputs.py.

Four things the first version did not report:

  dose      the transfer gap as a function of how much the vision tower's linear
            weights were changed, with simulated quantizers and norm-matched noise
            on one axis (results/raw/eval/dose, model B)
  ens       an adversary who expects the image pathway to be disturbed: the same
            attack averaged over the released weights and a noisy-vision copy
  mattack   the surrogate-ensemble transfer arm, which was run in the formal
            matrix and not reported
  matrix    what the cross-build matrix says within a block and across it,
            including its asymmetry, which the first version read only as blocks

Usage:
  python revision_outputs.py --raw results/raw/eval --dose results/raw/eval/dose \
      --rho results/builds/dose_rho_B.json --tables tables --figures figures/src \
      --out results/revision/revision_numbers.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import metrics as M  # noqa: E402
import make_outputs as MO  # noqa: E402

READOUT = "task_error"
EPS = 4.0


def save_fig(fig, figures: Path, stem: str, title: str):
    """Write the SVG the repository keeps and the PDF the paper includes.

    The first set of figures was exported SVG to PDF through a browser; writing
    the PDF from the same figure object skips a step that cannot be rerun
    headlessly on this machine, and the two come out of the same rcParams.
    """
    import matplotlib.pyplot as plt
    svg = figures / f"{stem}.svg"
    fig.savefig(svg, format="svg", bbox_inches="tight")
    out = figures.parent / "out"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{stem}.pdf", format="pdf", bbox_inches="tight")
    plt.close(fig)
    MO.add_svg_title(svg, title)
    return svg


def rows_of(path: Path) -> dict:
    return {r["item_id"]: r
            for r in (json.loads(l) for l in
                      path.read_text(encoding="utf-8").splitlines() if l.strip())}


def acc(recs: dict) -> float:
    v = [r.get("correct") for r in recs.values() if r.get("correct") is not None]
    return float(np.mean(v)) if v else float("nan")


# --------------------------------------------------------------------- dose
def dose_rows(dose_dir: Path, data: dict, rho_file: Path, nb: int) -> list:
    """One row per dose: rho, transfer success, gap against the released source,
    and the clean accuracy of the dosed build."""
    rho = {}
    spec = json.loads(rho_file.read_text(encoding="utf-8"))
    for r in spec["rows"]:
        if r["mode"] == "rtn":
            rho[f"rtn{int(r['level'])}"] = r["rho"]
        elif r["mode"] == "noise":
            rho[f"noise{str(r['level']).replace('0.', '').ljust(2, '0')}"] = r["rho"]
        else:
            rho["nf4vis"] = r["rho"]
    # the ladder's names, as revision_runs.sh writes them
    name_rho = {"rtn8": rho.get("rtn8"), "rtn6": rho.get("rtn6"), "rtn5": rho.get("rtn5"),
                "rtn4": rho.get("rtn4"), "rtn3": rho.get("rtn3"),
                "noise01": 0.01, "noise036": 0.036, "noise07": 0.07,
                "noise15": 0.15, "noise30": 0.30}
    adv_main = data.get(("B", "released", "targeted", EPS, 0, "adv"), {})
    src = adv_main.get("released")
    out = []
    if src is None:
        return out
    # the real NF4 vision-only build belongs on the same axis
    if "nf4vis" in adv_main:
        pc = MO.pc_of(src, adv_main["nf4vis"], READOUT)
        cf = Path("results/raw/eval/main/"
                  "B-released-targeted-eps4-s0--on-nf4vis-clean.jsonl")
        out.append(dict(build="nf4vis", kind="NF4 (bitsandbytes), vision only",
                        rho=rho.get("nf4vis"), n=int(pc.count.sum()),
                        asr=M.asr(pc), gap=M.gap_ci(pc, n_boot=nb),
                        clean_acc=acc(rows_of(cf)) if cf.exists() else None))
    for name, rv in name_rho.items():
        f = dose_dir / f"B-released-targeted-eps4-s0--on-{name}-adv.jsonl"
        if not f.exists():
            continue
        tgt = rows_of(f)
        pc = MO.pc_of(src, tgt, READOUT)
        c = dose_dir / f"B-released-targeted-eps4-s0--on-{name}-clean.jsonl"
        out.append(dict(build=name,
                        kind=("round-to-nearest %d-bit, vision only" % int(name[3:])
                              if name.startswith("rtn")
                              else "norm-matched noise, vision only"),
                        rho=rv, n=int(pc.count.sum()), asr=M.asr(pc),
                        gap=M.gap_ci(pc, n_boot=nb),
                        clean_acc=acc(rows_of(c)) if c.exists() else None))
    out.sort(key=lambda r: (r["rho"] is None, r["rho"]))
    return out


def fig_dose(rows: list, figures: Path):
    plt = MO.setup_mpl()
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    groups = {"round": ("o", MO.COLOR["nf4vis"], "simulated $k$-bit quantizer"),
              "noise": ("s", MO.COLOR["floor"], "norm-matched random noise"),
              "nf4": ("D", MO.COLOR["nf4both"], "NF4, the published quantizer")}
    seen = set()
    for r in rows:
        if r["rho"] is None:
            continue
        g = "nf4" if r["build"] == "nf4vis" else ("round" if r["build"].startswith("rtn")
                                                 else "noise")
        mk, col, lab = groups[g]
        p, lo, hi = r["gap"]
        # a dose that has broken the model is not a point on the same curve: its
        # gap falls because the build answers the clean question wrongly
        broken = r["clean_acc"] is not None and r["clean_acc"] < 0.95
        ax.errorbar(r["rho"], p, yerr=[[p - lo], [hi - p]], fmt=mk,
                    color=col, capsize=2, markersize=4.5, lw=1.0,
                    markerfacecolor=("white" if broken else col),
                    label=lab if g not in seen else None, zorder=3)
        if broken:
            ax.annotate("clean accuracy\n%.2f" % r["clean_acc"],
                        (r["rho"], p), textcoords="offset points",
                        xytext=(-6, -4), ha="right", va="top", fontsize=6.0,
                        color="#555555")
        seen.add(g)
    ax.set_xscale("log")
    # plain decimal ticks: the exponent of a scientific-notation label comes out
    # below the 6 pt floor once the figure is set at one column
    ax.set_xticks([0.01, 0.02, 0.05, 0.1, 0.2, 0.4])
    ax.set_xticklabels(["0.01", "0.02", "0.05", "0.1", "0.2", "0.4"])
    ax.minorticks_off()
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlabel(r"relative change to the vision weights $\rho$")
    ax.set_ylabel("gap $G$")
    ax.legend(frameon=False, loc="upper left", fontsize=6)
    ax.set_ylim(-0.08, 0.72)
    fig.tight_layout()
    return save_fig(fig, figures, "fig8_dose_B_targeted_task_error",
                    "Transfer gap against the size of the vision-weight change")


# --------------------------------------------------------- the four readings
def fig_readings(data: dict, figures: Path, model="A", obj="targeted", eps=EPS,
                 build="nf4vis", nb=2000):
    """Four quantities measured on the same build, side by side.

    The first version of this figure subtracted them in sequence, which treated a
    transfer gap and a floor as if they were increments of one budget. They are
    four separate measurements of the same build, and the point is their relative
    size, so they are drawn as four bars and nothing is subtracted.
    """
    plt = MO.setup_mpl()
    key = (model, "released", obj, eps, 0, "adv")
    if key not in data or build not in data[key]:
        return None
    src, tgt = data[key]["released"], data[key][build]
    g_task = M.gap_ci(MO.pc_of(src, tgt, "task_error"), n_boot=nb)
    g_str = M.gap_ci(MO.pc_of(src, tgt, "target_hit"), n_boot=nb)
    dkey = (model, build, obj, eps, 0, "adv")
    g_dir = None
    if dkey in data and build in data[dkey]:
        ids_d = sorted(data[dkey][build])
        ids_r = sorted(src)
        a = np.array([MO.success_of(src[i], "task_error") for i in ids_r], dtype=float)
        b = np.array([MO.success_of(data[dkey][build][i], "task_error")
                      for i in ids_d], dtype=float)
        g_dir = (float(a.mean() - b.mean()),) + tuple(
            M.ratio_ci(a - b.mean(), np.ones_like(a), n_boot=nb)[1:])
    floors = [abs(M.gap(MO.pc_of(src, data[key][f], "task_error")))
              for f in MO.FLOOR_KEYS if f in data[key]]
    mf = (max(floors), float("nan"), float("nan")) if floors else None

    bars = [("transfer,\ncontainment", g_str, "#999999"),
            ("transfer,\ntask", g_task, "#B3541E")]
    if g_dir:
        bars.append(("direct attack,\ntask", g_dir, "#1B6CA8"))
    if mf:
        bars.append(("weight\nfloor", mf, "#444444"))
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    for i, (lab, v, col) in enumerate(bars):
        ax.bar(i, v[0], color=col, width=0.6)
        if v[1] == v[1]:
            ax.errorbar(i, v[0], yerr=[[v[0] - v[1]], [v[2] - v[0]]], fmt="none",
                        ecolor="k", capsize=2.5, lw=0.8)
        top = v[2] if v[2] == v[2] else v[0]
        ax.text(i, (top + 0.022) if v[0] >= 0 else (v[1] - 0.05),
                f"{v[0]:+.3f}", ha="center", fontsize=6.5)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(range(len(bars)))
    ax.set_xticklabels([b[0] for b in bars], fontsize=6.5)
    ax.set_ylabel("gap $G$")
    lo = min(b[1][0] for b in bars)
    hi = max(b[1][0] for b in bars)
    ax.set_ylim(lo - 0.10, hi + 0.10)
    fig.tight_layout()
    p = save_fig(fig, figures, f"fig5_readings_{model}_{obj}_{build}",
                 "Four readings of the same build, measured separately")
    print(f"readings: containment {g_str[0]:.3f} task {g_task[0]:.3f} "
          f"direct {g_dir[0] if g_dir else None} floor {mf[0] if mf else None}")
    return p


# ---------------------------------------------------------------- ensemble
def ens_rows(data: dict, nb: int) -> list:
    """The adaptive arm, paired against the naive arm on the same images."""
    ens = data.get(("B", "ens2", "targeted", EPS, 0, "adv"), {})
    naive = data.get(("B", "released", "targeted", EPS, 0, "adv"), {})
    if not ens or not naive:
        return []
    ids = sorted(set(ens.get("released", {})) & set(naive.get("released", {})))
    out = []
    for tgt in ("released", "nf4vis", "nf4both", "nf4lm"):
        if tgt not in ens or tgt not in naive:
            continue
        sub_e = {i: ens[tgt][i] for i in ids if i in ens[tgt]}
        sub_n = {i: naive[tgt][i] for i in ids if i in naive[tgt]}
        src_e = {i: ens["released"][i] for i in sub_e}
        src_n = {i: naive["released"][i] for i in sub_n}
        pce = MO.pc_of(src_e, sub_e, READOUT)
        pcn = MO.pc_of(src_n, sub_n, READOUT)
        # the difference in success on the same build and the same images
        common = sorted(set(sub_e) & set(sub_n))
        a = np.array([MO.success_of(sub_e[i], READOUT) for i in common], dtype=float)
        b = np.array([MO.success_of(sub_n[i], READOUT) for i in common], dtype=float)
        diff = M.ratio_ci(a - b, np.ones_like(a), n_boot=nb)
        out.append(dict(target=tgt, n=len(common),
                        asr_ens=M.asr(pce), asr_naive=M.asr(pcn),
                        gap_ens=M.gap_ci(pce, n_boot=nb),
                        gap_naive=M.gap_ci(pcn, n_boot=nb),
                        ens_minus_naive=diff))
    return out


# ----------------------------------------------------------------- mattack
def mattack_rows(data: dict, model: str, nb: int) -> list:
    adv = data.get((model, "mattack", "transfer", 16.0, 0, "adv"), {})
    src = adv.get("released")
    if not src:
        return []
    out = []
    for tgt in sorted(adv):
        pc = MO.pc_of(src, adv[tgt], READOUT)
        out.append(dict(target=tgt, n=int(pc.count.sum()), asr=M.asr(pc),
                        gap=M.gap_ci(pc, n_boot=nb)))
    return out


# ------------------------------------------------------------------ matrix
VIS_Q = {"nf4both", "nf4vis"}          # the builds whose vision tower is quantized


def matrix_stats(data: dict, model: str, nb: int) -> dict:
    """Row-by-column success, and what it says within and across the two blocks."""
    srcs = ["released", "nf4both", "nf4lm", "nf4vis", "awq", "gptq", "w8a8"]
    cells = {}
    for s in srcs:
        adv = data.get((model, s, "targeted", EPS, 0, "adv"), {})
        for t in srcs:
            if t in adv:
                pc = MO.pc_of(adv[t], adv[t], READOUT)
                cells[(s, t)] = M.asr(pc)
    def block(x):
        return "visq" if x in VIS_Q else "visfp"
    within, across, diag = [], [], []
    for (s, t), v in cells.items():
        if s == t:
            diag.append(v)
        elif block(s) == block(t):
            within.append(v)
        else:
            across.append(v)
    asym = []
    for i, s in enumerate(srcs):
        for t in srcs[i + 1:]:
            if (s, t) in cells and (t, s) in cells:
                asym.append(dict(a=s, b=t, ab=cells[(s, t)], ba=cells[(t, s)],
                                 diff=round(cells[(s, t)] - cells[(t, s)], 4)))
    asym.sort(key=lambda r: -abs(r["diff"]))
    return dict(
        n_cells=len(cells),
        diagonal_mean=round(float(np.mean(diag)), 4) if diag else None,
        within_block_mean=round(float(np.mean(within)), 4) if within else None,
        across_block_mean=round(float(np.mean(across)), 4) if across else None,
        within_block_min=round(float(np.min(within)), 4) if within else None,
        within_block_shortfall_vs_diagonal=(
            round(float(np.mean(diag) - np.mean(within)), 4) if within else None),
        across_block_shortfall_vs_diagonal=(
            round(float(np.mean(diag) - np.mean(across)), 4) if across else None),
        most_asymmetric_pairs=asym[:5],
        cells={f"{s}->{t}": round(v, 4) for (s, t), v in sorted(cells.items())})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="results/raw/eval/main")
    ap.add_argument("--dose", default="results/raw/eval/dose")
    ap.add_argument("--rho", default="results/builds/dose_rho_B.json")
    ap.add_argument("--tables", default="tables")
    ap.add_argument("--figures", default="figures/src")
    ap.add_argument("--out", default="results/revision/revision_numbers.json")
    ap.add_argument("--n_boot", type=int, default=10000)
    a = ap.parse_args()

    data = MO.load(Path(a.raw))
    tables, figures = Path(a.tables), Path(a.figures)
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)

    out = {}
    dose = dose_rows(Path(a.dose), data, Path(a.rho), a.n_boot)
    out["dose"] = dose
    if dose:
        print(f"dose: {len(dose)} builds")
        for r in dose:
            print(f"  {r['build']:9s} rho={r['rho']} asr={r['asr']:.3f} "
                  f"G={MO.ci(r['gap'])} clean={r['clean_acc']}")
        fig_dose(dose, figures)
        def label(r):
            if r["build"].startswith("rtn"):
                return "rounding, %s-bit" % r["build"][3:]
            return "NF4 quantizer" if r["build"] == "nf4vis" else "random noise"
        rows = [[label(r), MO.fmt(r["rho"], 3), MO.fmt(r["asr"]), MO.ci(r["gap"]),
                 MO.fmt(r["clean_acc"], 3) if r["clean_acc"] is not None else "--"]
                for r in dose]
        MO.tex_table(
            tables / "table6_dose_B.tex",
            "The Transfer Gap Against the Size of the Vision-Weight Change\\\\"
            "Model B, targeted, task error readout, 4/255. One perturbation set, "
            "generated on the released weights, carried to every dosed build; "
            "$\\rho$ is the relative Frobenius change to the vision tower's "
            "linear weights, success is the transfer success rate and clean the "
            "build's accuracy on unperturbed images",
            "l" + "r" * 4,
            ["change", "$\\rho$", "success", "gap $G$", "clean"],
            rows, "tab:dose-B", False)

    out["ensemble"] = ens_rows(data, a.n_boot)
    for r in out["ensemble"]:
        print(f"ens on {r['target']:9s} n={r['n']} ens={r['asr_ens']:.3f} "
              f"naive={r['asr_naive']:.3f} diff={MO.ci(r['ens_minus_naive'])}")
    if out["ensemble"]:
        rows = [[MO.PRETTY.get(r["target"], r["target"]), MO.fmt(r["asr_naive"]),
                 MO.fmt(r["asr_ens"]), MO.ci(r["ens_minus_naive"])]
                for r in out["ensemble"]]
        MO.tex_table(
            tables / "table7_ensemble_B.tex",
            "An Adversary Who Expects the Image Pathway to Be Disturbed\\\\"
            "Model B, targeted attack, task error readout, budget 4/255, the same "
            "300 images; the adaptive attack averages the loss over the released "
            "weights and one copy with norm-matched noise on the vision tower "
            "($\\rho = 0.036$) and never sees a deployment build",
            "l" + "r" * 3,
            ["evaluated on", "success, attack on released weights",
             "success, adaptive attack", "difference"],
            rows, "tab:ensemble-B", True)

    for m in ("A", "B"):
        out[f"mattack_{m}"] = mattack_rows(data, m, a.n_boot)
        for r in out[f"mattack_{m}"]:
            print(f"mattack {m} on {r['target']:11s} asr={r['asr']:.3f} "
                  f"G={MO.ci(r['gap'])}")
    if False and out["mattack_A"]:   # its seven numbers are in the running text
        order = ["released", "nf4vis", "nf4both", "nf4lm", "awq", "gptq", "w8a8"]
        by = {r["target"]: r for r in out["mattack_A"]}
        keep = [by[t] for t in order if t in by]
        rows = [[MO.PRETTY.get(r["target"], r["target"]), MO.fmt(r["asr"]),
                 MO.ci(r["gap"])] for r in keep]
        MO.tex_table(
            tables / "table8_mattack_A.tex",
            "The Surrogate-Ensemble Transfer Attack Across Builds\\\\"
            "Model A, M-Attack at its own defaults (16/255, 300 steps, CLIP "
            "ViT-B/16 and ViT-B/32), task error readout, 600 images; the attack "
            "never sees the victim, so no build is its source",
            "l" + "r" * 2,
            ["evaluated on", "success", "gap against released precision"],
            rows, "tab:mattack-A", False)

    fig_readings(data, figures, nb=a.n_boot)

    out["matrix_A"] = matrix_stats(data, "A", a.n_boot)
    print(json.dumps({k: v for k, v in out["matrix_A"].items() if k != "cells"},
                     indent=1))

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
