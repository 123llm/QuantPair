"""results/raw -> tables/*.tex and figures/src/*.svg.

Nothing here reads a number that is not in a file under results/. The table and
figure list is the one frozen in the master prompt section 5.x, and every output
carries the files it was computed from so a reviewer's question can be traced
back to records.

Record files are named by the matrix driver:
    {model}-{src}-{objective}-eps{e}-s{seed}--on-{target}-{adv|clean}.jsonl
so the cell a record belongs to is readable from its name and no separate index
has to be kept in step with the data.

Run it on synthetic records first; --fake writes a consistent set into a scratch
directory and generates every output from them, which is how the pipeline is
checked before any real data exists.

Usage:
  python make_outputs.py --fake --out_root /tmp/fakerun
  python make_outputs.py --raw results/raw/eval --tables tables --figures figures/src
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metrics as M  # noqa: E402

COLOR = {"released": "#1f4e9c", "nf4both": "#8c2f16", "nf4lm": "#c05621",
         "nf4vis": "#dd8b2c", "awq": "#eebb6a", "gptq": "#eebb6a",
         "gguf": "#eebb6a", "w8a8": "#6b46a8", "floor": "#8a8a8a",
         "floorband": "#d9d9d9"}
PRETTY = {"released": "released precision", "nf4both": "NF4, vision and language",
          "nf4lm": "NF4, language only", "nf4vis": "NF4, vision only",
          "awq": "AWQ", "gptq": "GPTQ", "gguf": "GGUF Q4\\_K\\_M",
          "w8a8": "simulated W8A8", "mid": "residual added back",
          "mneg": "residual negated",
          "mrand0": "random noise, seed 0", "mrand1": "random noise, seed 1",
          "mrand2": "random noise, seed 2",
          "mshuf0": "permuted residual, seed 0",
          "mshuf1": "permuted residual, seed 1",
          "mshuf2": "permuted residual, seed 2",
          "mhalf_fp32": "released weights, float32 arithmetic",
          "mhalf_fp16": "released weights rounded to float16",
          "mhalf_arith": "released weights, float32 arithmetic",
          "mhalf_store": "released weights rounded to float16"}
# The half-precision arms were renamed once the measurements showed that neither
# isolates storage on its own. The pre-experiment ran before the rename, so both
# spellings are recognised and the old ones are labelled as what they were.
FLOOR_KEYS = ("mhalf_fp32", "mhalf_fp16", "mhalf_arith", "mhalf_store",
              "mrand0", "mrand1", "mrand2", "mshuf0", "mshuf1", "mshuf2")
HALF_ARMS = (("mhalf_fp32", "mhalf_arith"), ("mhalf_fp16", "mhalf_store"))
# Two shapes of attack tag: the white-box arms carry an objective, and the
# transfer arm carries its surrogate set instead, because its objective is fixed
# by the published implementation. Its records are read with objective "transfer"
# so it can be selected like any other attack.
NAME = re.compile(r"^(?P<model>[AB])-(?P<src>[^-]+)-(?P<obj>untargeted|targeted)"
                  r"-eps(?P<eps>[\d.]+)-s(?P<seed>\d+)(?P<sfx>-fp32)?"
                  r"--on-(?P<tgt>[^-]+)-(?P<which>adv|clean)$")
NAME_TRANSFER = re.compile(r"^(?P<model>[AB])-mattack-(?P<surrogates>[^-]+)"
                           r"-eps(?P<eps>[\d.]+)-s(?P<seed>\d+)"
                           r"--on-(?P<tgt>[^-]+)-(?P<which>adv|clean)$")
# the gradient-free arm: its objective is fixed by the protocol row, so like the
# transfer arm it occupies the objective slot with its own name
NAME_SQUARE = re.compile(r"^(?P<model>[AB])-(?P<src>[^-]+)-square"
                         r"-eps(?P<eps>[\d.]+)-s(?P<seed>\d+)"
                         r"--on-(?P<tgt>[^-]+)-(?P<which>adv|clean)$")


def parse_name(stem: str):
    m = NAME.match(stem)
    if m:
        return m.groupdict()
    m = NAME_TRANSFER.match(stem)
    if m:
        g = m.groupdict()
        return dict(model=g["model"], src="mattack", obj="transfer", eps=g["eps"],
                    seed=g["seed"], sfx=None, tgt=g["tgt"], which=g["which"])
    m = NAME_SQUARE.match(stem)
    if m:
        g = m.groupdict()
        return dict(model=g["model"], src=g["src"], obj="square", eps=g["eps"],
                    seed=g["seed"], sfx=None, tgt=g["tgt"], which=g["which"])
    return None


def load(raw: Path) -> dict:
    """{(model,src,obj,eps,seed,which): {target: {item_id: record}}}

    Records are kept whole rather than reduced to a success bit, because one
    attack supports two readouts and the primary endpoint uses the one that is
    not the attack's own objective (see READOUT).
    """
    out: dict = defaultdict(dict)
    for f in sorted(raw.glob("*.jsonl")):
        g = parse_name(f.stem)
        if not g:
            continue
        key = (g["model"], g["src"], g["obj"], float(g["eps"]), int(g["seed"]), g["which"])
        recs = [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
        out[key][g["tgt"]] = {r["item_id"]: r for r in recs}
    return out


# The two readouts of one attack run, protocol 5 and its 2026-12-08 append record.
# "task_error" is the model answering the question wrongly; under the targeted
# objective that is the collateral accuracy drop, and it carries the PRIMARY
# endpoint. "target_hit" is the targeted attack's own success under the task-level
# (semantic) criterion. Which attack an endpoint comes from and which readout it
# uses are separate choices, so they are separate arguments everywhere below.
READOUT = ("task_error", "target_hit")
PRIMARY = dict(objective="targeted", readout="task_error")


def success_of(rec: dict, readout: str) -> int:
    if readout == "target_hit":
        for k in ("target_semantic", "target_contains", "target_exact"):
            if k in rec:
                return int(rec[k])
        return 0
    return int(not rec.get("correct", 0))


def shared(src_map: dict, tgt_map: dict) -> int:
    """How many items the two record sets have in common. Zero means one of them
    is empty or still being written, which is normal mid-run."""
    return len(set(src_map) & set(tgt_map))


def pc_of(src_map: dict, tgt_map: dict, readout: str) -> M.PairedCounts:
    ids = sorted(set(src_map) & set(tgt_map))
    if not ids:
        raise ValueError("the two record sets share no items")
    s = np.array([success_of(src_map[i], readout) for i in ids], dtype=np.int64)
    t = np.array([success_of(tgt_map[i], readout) for i in ids], dtype=np.int64)
    groups = np.arange(len(ids))                # one question per image
    return M.paired_counts(s, t, groups)


# --------------------------------------------------------------------------- #
# tables
# --------------------------------------------------------------------------- #
def tex_table(path: Path, caption: str, colspec: str, header: list, rows: list,
              label: str, full_width: bool):
    """A booktabs three-line table. Full-width ones fill \\textwidth with the
    columns spread evenly, never \\resizebox (figures_svg.md 7)."""
    env = "table*" if full_width else "table"
    if full_width:
        open_t = ("\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}"
                  + colspec + "@{}}")
        close_t = "\\end{tabular*}"
    else:
        open_t, close_t = "\\begin{tabular}{" + colspec + "}", "\\end{tabular}"
    lines = [f"\\begin{{{env}}}[!t]", "\\centering",
             f"\\caption{{{caption}}}", f"\\label{{{label}}}", open_t, "\\toprule",
             " & ".join(header) + " \\\\", "\\midrule"]
    lines += [" & ".join(r) + " \\\\" for r in rows]
    lines += ["\\bottomrule", close_t, f"\\end{{{env}}}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def fmt(x, nd=3):
    return "--" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def ci(t):
    p, lo, hi = t
    return f"{p:.3f} [{lo:.3f}, {hi:.3f}]"


def table2(data: dict, tables: Path, model: str, obj: str, eps: float, nb: int,
           readout: str = "task_error"):
    """Paired main result: direct and transfer success, gap, asymmetry,
    discordance, the floors, with intervals."""
    key_adv = (model, "released", obj, eps, 0, "adv")
    if key_adv not in data:
        return None
    adv = data[key_adv]
    src_map = adv.get("released")
    if src_map is None:
        return None
    floors = []
    for fk in FLOOR_KEYS:
        if fk in adv:
            floors.append(pc_of(src_map, adv[fk], readout))
    rows = []
    # the weight-space controls have a table of their own; listing them beside
    # AWQ invites them to be read as the same kind of object, which they are not
    skip = set(FLOOR_KEYS) | {"released", "mid", "mneg"}
    for tgt in [t for t in adv if t not in skip]:
        pc = pc_of(src_map, adv[tgt], readout)
        direct = data.get((model, tgt, obj, eps, 0, "adv"), {}).get(tgt)
        n10, n01 = M.discordance(pc)
        exc = M.excess_over_floors(pc, floors, n_boot=nb) if floors else None
        rows.append([PRETTY.get(tgt, tgt),
                     fmt(M.asr(pc_of(direct, direct, readout)) if direct else None),
                     ci(M.transfer_rate_ci(pc, n_boot=nb)),
                     ci(M.gap_ci(pc, n_boot=nb)),
                     f"{(n10+n01)/pc.count.sum():.3f}",
                     fmt(exc["max_floor"]) if exc else "--",
                     fmt(exc["excess"]) if exc else "--"])
    return tex_table(
        tables / f"table2_paired_{model}_{obj}_{readout}.tex",
        "Paired success of one perturbation set across deployment builds\\\\"
        f"Model {model}, {obj} objective, {readout.replace('_', ' ')} readout, "
        f"budget {eps:g}/255, bootstrap intervals over images. The floor is the "
        "largest of the noise and weight-space controls; those controls disturb "
        "the vision tower as much as the NF4 build does, so $E$ is too strict a "
        "reading for a build that leaves the image pathway untouched",
        "l" + "r" * 6, ["build", "direct", "transfer rate", "gap $G$",
                        "discord. $\\mathcal{D}$", "max floor", "excess $E$"],
        rows, f"tab:paired-{model}-{obj}-{readout}", True)


def table3(data: dict, tables: Path, model: str, eps: float, nb: int,
           readout: str = "task_error"):
    """The spine: the three component-level builds and the contrast Delta."""
    rows = []
    for obj in ("untargeted", "targeted"):
        adv = data.get((model, "released", obj, eps, 0, "adv"), {})
        src = adv.get("released")
        if not src or "nf4vis" not in adv or "nf4lm" not in adv:
            continue
        g = {b: M.gap_ci(pc_of(src, adv[b], readout), n_boot=nb) for b in
             ("nf4both", "nf4lm", "nf4vis") if b in adv}
        ids = sorted(set(src) & set(adv["nf4vis"]) & set(adv["nf4lm"]))
        d_vis = np.array([success_of(adv["nf4vis"][i], readout) for i in ids])
        d_lm = np.array([success_of(adv["nf4lm"][i], readout) for i in ids])
        s = np.array([success_of(src[i], readout) for i in ids])
        num = (s - d_vis) - (s - d_lm)          # the contrast, paired per image
        delta = M.ratio_ci(num, np.ones_like(num), n_boot=nb)
        rows.append([obj] + [ci(g[b]) if b in g else "--"
                             for b in ("nf4both", "nf4lm", "nf4vis")] + [ci(delta)])
    if not rows:
        return None
    return tex_table(
        tables / f"table3_component_{model}_{readout}.tex",
        "What gets quantized, and the contrast between the two halves\\\\"
        f"Model {model}, budget {eps:g}/255; $\\Delta$ is the gap of the "
        "vision-only build minus the gap of the language-only build, paired "
        "per image",
        "l" + "r" * 4, ["objective", "$G$ (vision+language)", "$G$ (language only)",
                        "$G$ (vision only)", "contrast $\\Delta$"],
        rows, f"tab:component-{model}-{readout}", True)


def table4(data: dict, tables: Path, model: str, obj: str, eps: float, nb: int,
           readout: str = "task_error"):
    """The exclusion checks and the three weight-space controls."""
    adv = data.get((model, "released", obj, eps, 0, "adv"), {})
    src = adv.get("released")
    if not src:
        return None
    rows = []
    for b in ("mid", "mneg", "mrand0", "mrand1", "mrand2",
              "mshuf0", "mshuf1", "mshuf2",
              # both spellings: the arms were renamed after the pre-experiment
              "mhalf_fp32", "mhalf_fp16", "mhalf_store", "mhalf_arith"):
        if b not in adv:
            continue
        pc = pc_of(src, adv[b], readout)
        n10, n01 = M.discordance(pc)
        rows.append([PRETTY.get(b, b), ci(M.gap_ci(pc, n_boot=nb)),
                     fmt(M.asymmetry(pc)), f"{(n10+n01)/pc.count.sum():.3f}",
                     (lambda q: "$<0.001$" if q < 0.001 else f"{q:.3f}")(
                         M.mcnemar_exact(n10, n01))])
    if not rows:
        return None
    return tex_table(
        tables / f"table4_controls_{model}_{obj}_{readout}.tex",
        "Weight-space controls and the half-precision floors\\\\"
        f"Model {model}, {obj} objective, budget {eps:g}/255; the identity "
        "control must reproduce the NF4 build and is a self-check",
        # full width: the control names are sentences, and at one column the row
        # ran 100 pt past the margin
        "lrrrr", ["control", "gap $G$", "asym. $\\mathcal{A}$",
                  "discord. $\\mathcal{D}$", "McNemar $p$"],
        rows, f"tab:controls-{model}-{obj}-{readout}", True)


# --------------------------------------------------------------------------- #
# figures
# --------------------------------------------------------------------------- #
def add_svg_title(path, title: str) -> None:
    """Put a <title> just inside <svg>. svg_check asks for one and it is what a
    screen reader announces; matplotlib does not write one."""
    t = path.read_text(encoding="utf-8")
    if "<title>" in t:
        return
    i = t.find(">", t.find("<svg"))
    if i < 0:
        return
    esc = (title.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))
    path.write_text(t[:i + 1] + f"\n <title>{esc}</title>" + t[i + 1:],
                    encoding="utf-8")


def setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    # the paper's data-figure style (paper-master-prompt figures_svg.md 2B): the
    # body's serif face with STIX mathematics, a closed thin frame with short ticks,
    # a light major grid drawn below the data, frameless legends
    matplotlib.rcParams.update({
        "svg.fonttype": "none",           # text stays text in the SVG
        "pdf.fonttype": 42,
        "font.family": "serif", "font.serif": ["Times New Roman", "Times", "Nimbus Roman"],
        "mathtext.fontset": "stix", "font.size": 7.5,
        "axes.labelsize": 7.5, "axes.titlesize": 7.5,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.linewidth": 0.6, "lines.linewidth": 1.2,
        "axes.spines.top": True, "axes.spines.right": True,
        "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "axes.grid": True, "grid.color": "#E6E6E6", "grid.linewidth": 0.5,
        "axes.axisbelow": True, "legend.frameon": False,
        "figure.dpi": 300,
    })
    import matplotlib.pyplot as plt
    return plt


def fig4(data, figures, model, obj, eps, nb, readout="task_error"):
    """Gap per build against the band spanned by the noise floors."""
    plt = setup_mpl()
    adv = data.get((model, "released", obj, eps, 0, "adv"), {})
    src = adv.get("released")
    if not src:
        return None
    builds = [b for b in ("nf4both", "nf4lm", "nf4vis", "awq", "gptq", "w8a8")
              if b in adv]
    gaps = [M.gap_ci(pc_of(src, adv[b], readout), n_boot=nb) for b in builds]
    fl = [M.gap(pc_of(src, adv[f], readout)) for f in FLOOR_KEYS if f in adv]
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    if fl:
        ax.axhspan(min(fl), max(fl), color=COLOR["floorband"], zorder=0,
                   label="range of the noise floors")
    for i, (b, (p, lo, hi)) in enumerate(zip(builds, gaps)):
        ax.errorbar(i, p, yerr=[[p - lo], [hi - p]], fmt="o", color=COLOR.get(b, "k"),
                    capsize=2.5, markersize=5, zorder=3)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(range(len(builds)))
    ax.set_xticklabels([PRETTY.get(b, b).replace("\\_", "_") for b in builds],
                       rotation=22, ha="right", fontsize=7.5)
    # G is released-precision success minus the build's on the same images; the
    # earlier label said "direct - transfer", which names a different pair
    ax.set_ylabel("gap $G$ (released $-$ build)")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    p = figures / f"fig4_gaps_{model}_{obj}_{readout}.svg"
    fig.savefig(p, format="svg", bbox_inches="tight")
    out = figures.parent / "out"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"fig4_gaps_{model}_{obj}_{readout}.pdf", format="pdf",
                bbox_inches="tight")
    plt.close(fig)
    add_svg_title(p, "Cross-precision gap per build, against the noise floors")
    return p


def fig6(data, figures, model, obj, nb, readout="task_error"):
    """The gap against the budget, direct filled and transfer hollow."""
    plt = setup_mpl()
    eps_all = sorted({k[3] for k in data if k[0] == model and k[1] == "released"
                      and k[2] == obj and k[5] == "adv"})
    if len(eps_all) < 2:
        return None
    # one column: the legend sits inside, under the curves, where the panel has
    # free space, because a legend to the right halves the plotting area
    fig, ax = plt.subplots(figsize=(3.4, 2.7))
    # The reference is the released build evaluated on its own perturbations. It
    # is one number per budget, not one per arm: plotting it once per arm gave
    # three curves that coincided by construction and a legend that called each
    # of them a direct attack on a build it was never run against.
    ref_x, ref_y = [], []
    for e in eps_all:
        adv = data.get((model, "released", obj, e, 0, "adv"), {})
        if "released" in adv:
            pc = pc_of(adv["released"], adv["released"], readout)
            ref_x.append(e); ref_y.append(M.asr(pc, "src"))
    if ref_x:
        ax.plot(ref_x, ref_y, "-o", color="#333333", ms=4,
                label="released precision, on its own perturbations")
    for b in ("nf4both", "nf4lm", "nf4vis"):
        xs, trans = [], []
        for e in eps_all:
            adv = data.get((model, "released", obj, e, 0, "adv"), {})
            if b not in adv or "released" not in adv:
                continue
            pc = pc_of(adv["released"], adv[b], readout)
            xs.append(e); trans.append(M.asr(pc, "tgt"))
        if not xs:
            continue
        ax.plot(xs, trans, "--o", color=COLOR[b], ms=4, mfc="white",
                label=f"carried to {PRETTY[b]}")
    ax.set_xlabel("budget ($1/255$)"); ax.set_ylabel("success rate")
    ax.set_xticks(eps_all)
    ax.set_xticklabels([f"{e:g}" for e in eps_all])
    ax.set_xlim(min(eps_all) - 0.6, max(eps_all) + 0.6)
    ax.set_ylim(0, 1.0)
    ax.legend(frameon=False, fontsize=6.5, loc="lower right", handlelength=1.8,
              labelspacing=0.3, borderaxespad=0.2)
    fig.tight_layout()
    p = figures / f"fig6_budget_{model}_{obj}_{readout}.svg"
    fig.savefig(p, format="svg", bbox_inches="tight")
    out = figures.parent / "out"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"fig6_budget_{model}_{obj}_{readout}.pdf", format="pdf",
                bbox_inches="tight")
    plt.close(fig)
    add_svg_title(p, "Success rate against attack budget, carried to each build")
    return p


def fig5(data, figures, model, obj, eps, build="nf4vis"):
    """What survives each control, in the order formalization.md section 4 fixes.

    Bars are levels, not increments: each one is what remains of the gap once the
    control named beneath it is applied. The order matters and the caption says so.
    """
    plt = setup_mpl()
    key = (model, "released", obj, eps, 0, "adv")
    if key not in data or build not in data[key] or "released" not in data[key]:
        return None
    src, tgt = data[key]["released"], data[key][build]
    ids = sorted(set(src) & set(tgt))
    if not ids:
        return None

    def rate(m, fn):
        return float(np.mean([fn(m[i]) for i in ids]))

    contains = lambda r: bool(r.get("target_contains"))
    task = lambda r: not bool(r.get("correct"))
    g_str = rate(src, contains) - rate(tgt, contains)
    g_task = rate(src, task) - rate(tgt, task)

    # the direct arm: the same build attacked on itself
    dkey = (model, build, obj, eps, 0, "adv")
    rkey = (model, "released", obj, eps, 0, "adv")
    g_direct = None
    if dkey in data and build in data[dkey] and "released" in data[rkey]:
        d_ids = sorted(data[dkey][build])
        r_ids = sorted(data[rkey]["released"])
        g_direct = (float(np.mean([task(data[rkey]["released"][i]) for i in r_ids]))
                    - float(np.mean([task(data[dkey][build][i]) for i in d_ids])))

    floors = [abs(M.gap(pc_of(src, data[key][f], "task_error")))
              for f in FLOOR_KEYS if f in data[key] and shared(src, data[key][f])]
    max_floor = max(floors) if floors else 0.0

    labels = ["transfer,\nstring criterion", "transfer,\ntask criterion"]
    vals = [g_str, g_task]
    if g_direct is not None:
        labels.append("direct attack,\ntask criterion")
        vals.append(g_direct)
    labels.append("minus the\nlargest floor")
    vals.append((g_direct if g_direct is not None else g_task) - max_floor)

    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    colors = ["#999999", "#B3541E", "#1B6CA8", "#444444"][: len(vals)]
    ax.bar(range(len(vals)), vals, color=colors, width=0.6)
    ax.axhline(0, color="black", lw=0.8)
    for i, v in enumerate(vals):
        ax.text(i, v + (0.012 if v >= 0 else -0.028), f"{v:+.3f}",
                ha="center", fontsize=6)
    ax.set_xticks(range(len(vals)), labels, fontsize=6)
    ax.set_ylabel("gap $G$ remaining")
    ax.set_ylim(min(vals) - 0.08, max(vals) + 0.08)
    fig.tight_layout()
    p = figures / f"fig5_waterfall_{model}_{obj}_{build}.svg"
    fig.savefig(p, format="svg", bbox_inches="tight"); plt.close(fig)
    add_svg_title(p, "What remains of the gap after each control")
    return p


def fig7(data, figures, model, obj, eps, readout="task_error"):
    """Cross-build matrix: generated on a, evaluated on b."""
    plt = setup_mpl()
    srcs = [s for s in ("released", "nf4both", "nf4lm", "nf4vis", "awq", "gptq", "w8a8")
            if (model, s, obj, eps, 0, "adv") in data]
    tgts = [t for t in ("released", "nf4both", "nf4lm", "nf4vis", "awq", "gptq", "w8a8")
            if any(t in data[(model, s, obj, eps, 0, "adv")] for s in srcs)]
    if len(srcs) < 2 or len(tgts) < 2:
        return None
    Mx = np.full((len(srcs), len(tgts)), np.nan)
    for i, s in enumerate(srcs):
        cell = data[(model, s, obj, eps, 0, "adv")]
        for j, t in enumerate(tgts):
            if t in cell:
                Mx[i, j] = float(np.mean([success_of(r, readout)
                                          for r in cell[t].values()]))
    # full width: seven columns at 3.4 in put the cell annotations within a
    # character of each other, which reads as one run-on number
    fig, ax = plt.subplots(figsize=(7.0, 3.4))
    im = ax.imshow(Mx, cmap="Oranges", vmin=0, vmax=1)
    ax.set_xticks(range(len(tgts)), [PRETTY.get(t, t).replace("\\_", "_") for t in tgts],
                  rotation=40, ha="right")
    ax.set_yticks(range(len(srcs)), [PRETTY.get(s, s).replace("\\_", "_") for s in srcs])
    for i in range(len(srcs)):
        for j in range(len(tgts)):
            if not np.isnan(Mx[i, j]):
                ax.text(j, i, f"{Mx[i, j]:.2f}", ha="center", va="center",
                        fontsize=6, color="black" if Mx[i, j] < 0.6 else "white")
    ax.set_xlabel("evaluated on"); ax.set_ylabel("generated on")
    cb = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.04)
    cb.set_label("success rate", rotation=90, labelpad=6)
    fig.tight_layout()
    p = figures / f"fig7_matrix_{model}_{obj}_{readout}.svg"
    fig.savefig(p, format="svg", bbox_inches="tight"); plt.close(fig)
    add_svg_title(p, "Perturbation generated on one build, evaluated on another")
    return p


# --------------------------------------------------------------------------- #
def write_fake(raw: Path, n=120, seed=7):
    """Synthetic records with the real field names and the real file naming, so
    the whole pipeline can be exercised before any experiment has run."""
    rng = np.random.default_rng(seed)
    raw.mkdir(parents=True, exist_ok=True)
    ids = [f"fake_{i:04d}" for i in range(n)]
    # a transfer gap only where the vision tower is quantized
    rate = {"released": 0.60, "nf4both": 0.42, "nf4lm": 0.58, "nf4vis": 0.44,
            "awq": 0.59, "gptq": 0.58, "w8a8": 0.52,
            "mid": 0.43, "mneg": 0.44, "mrand0": 0.57, "mrand1": 0.58,
            "mrand2": 0.57, "mshuf0": 0.56, "mshuf1": 0.57, "mshuf2": 0.58,
            "mhalf_store": 0.59, "mhalf_arith": 0.60}
    for obj in ("untargeted", "targeted"):
        for eps in (2.0, 4.0, 8.0):
            scale = {2.0: 0.75, 4.0: 1.0, 8.0: 1.15}[eps]
            for tgt, r in rate.items():
                # the two readouts differ, as they do in the real data: the
                # targeted hit is rarer than the collateral accuracy drop
                err = rng.random(n) < min(0.98, r * scale)
                hit = err & (rng.random(n) < 0.25)
                recs = []
                for i, e, h in zip(ids, err, hit):
                    recs.append(dict(item_id=i, variant=tgt, dtype="released",
                                     output_text="B", first_token_id=33,
                                     correct=int(not e), target="a photo",
                                     target_exact=0, target_contains=int(h),
                                     target_semantic=int(h)))
                for src in (["released"] + ([tgt] if tgt in rate else [])):
                    f = raw / f"A-{src}-{obj}-eps{eps:g}-s0--on-{tgt}-adv.jsonl"
                    f.write_text("\n".join(json.dumps(r) for r in recs), encoding="utf-8")
    return raw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="results/raw/eval")
    ap.add_argument("--tables", default="tables")
    ap.add_argument("--figures", default="figures/src")
    ap.add_argument("--model", default="A")
    ap.add_argument("--eps", type=float, default=4.0)
    ap.add_argument("--n_boot", type=int, default=10000)
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--out_root", default="")
    a = ap.parse_args()

    raw = Path(a.raw)
    tables, figures = Path(a.tables), Path(a.figures)
    if a.fake:
        root = Path(a.out_root or "fakerun")
        raw, tables, figures = root / "raw", root / "tables", root / "figures"
        write_fake(raw)
        print(f"synthetic records in {raw}")
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)

    data = load(raw)
    print(f"loaded {len(data)} attack cells from {raw}")
    made = []
    combos = [(PRIMARY["objective"], PRIMARY["readout"])]          # the primary first
    for obj in ("targeted", "untargeted"):
        for rd in READOUT:
            if (obj, rd) not in combos and not (obj == "untargeted" and rd == "target_hit"):
                combos.append((obj, rd))
    for obj, rd in combos:
        print(f"  readout {rd} of the {obj} attack"
              + ("   <- the primary endpoint" if (obj, rd) ==
                 (PRIMARY["objective"], PRIMARY["readout"]) else ""))
        made += [table2(data, tables, a.model, obj, a.eps, a.n_boot, rd),
                 table4(data, tables, a.model, obj, a.eps, a.n_boot, rd),
                 fig4(data, figures, a.model, obj, a.eps, a.n_boot, rd),
                 fig6(data, figures, a.model, obj, a.n_boot, rd),
                 fig7(data, figures, a.model, obj, a.eps, rd),
                 # the waterfall is read at the primary endpoint only: it is a
                 # statement about one build under one criterion order
                 (fig5(data, figures, a.model, obj, a.eps)
                  if (obj, rd) == (PRIMARY["objective"], PRIMARY["readout"]) else None)]
    for rd in READOUT:
        made.append(table3(data, tables, a.model, a.eps, a.n_boot, rd))
    for p in made:
        print(("  wrote " + str(p)) if p else "  (skipped: records missing)")
    print(f"{sum(1 for p in made if p)} of {len(made)} outputs generated")


if __name__ == "__main__":
    main()
