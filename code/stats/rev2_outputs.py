"""Every table, figure and in-text number of the second revision, from one script.

The earlier generators (make_outputs.py, revision_outputs.py) drew a fresh
bootstrap for each table, so one quantity could carry two slightly different
intervals in two places (0.230 [0.183, 0.277] in one table and [0.185, 0.275] in
the next). Here one set of resampled image indices per sample size is drawn once,
from a fixed seed, and shared by every quantity: an interval is the same wherever
it is printed, and any two quantities on the same images are resampled together.

Sources (all under results/):
  raw/eval/main        the formal matrix, model A (another A100) and model B (RTX 4080)
  raw/eval/rev2        second-review runs on the RTX 4080, model B
  raw/eval/rev2_a100   second-review runs on the lab A100, self-contained units
  rev2/rho_layers_*    per-layer account of NF4 on each image pathway

Usage:  python rev2_outputs.py            (from the project root)
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import metrics as M  # noqa: E402
import make_outputs as MO  # noqa: E402

NB, SEED = 10000, 20261212
MAIN, REV2, A100 = (Path("results/raw/eval/main"), Path("results/raw/eval/rev2"),
                    Path("results/raw/eval/rev2_a100"))
REV3 = Path("results/raw/eval/rev3")      # third review round, RTX 4080 units
TABLES, FIGS, OUT = Path("tables"), Path("figures/src"), Path("results/rev2")
NUM: dict = {}
_IDX: dict = {}


# ------------------------------------------------------------------ primitives
def recs(path: Path):
    if not path.exists():
        return None
    return {r["item_id"]: r for r in (json.loads(l) for l in
            path.read_text(encoding="utf-8").splitlines() if l.strip())}


def idx(n: int):
    if n not in _IDX:
        _IDX[n] = np.random.default_rng(SEED + n).integers(0, n, size=(NB, n))
    return _IDX[n]


def vec(r: dict, ids, readout="task_error"):
    return np.array([MO.success_of(r[i], readout) for i in ids], dtype=float)


def mean_ci(x: np.ndarray):
    est = x[idx(len(x))].mean(axis=1)
    lo, hi = np.quantile(est, [0.025, 0.975])
    return float(x.mean()), float(lo), float(hi)


def common(*maps):
    ids = set(maps[0])
    for m in maps[1:]:
        ids &= set(m)
    return sorted(ids)


def gap(src: dict, tgt: dict, readout="task_error", ids=None):
    """(point, lo, hi), discordance, exact McNemar p, carried success, n."""
    ids = ids or common(src, tgt)
    s, t = vec(src, ids, readout), vec(tgt, ids, readout)
    n10, n01 = float(((s == 1) & (t == 0)).sum()), float(((s == 0) & (t == 1)).sum())
    return dict(g=mean_ci(s - t), d=(n10 + n01) / len(ids), p=M.mcnemar_exact(n10, n01),
                carried=float(t.mean()), own=float(s.mean()), n=len(ids))


def acc(r):
    if not r:
        return None
    v = [x["correct"] for x in r.values() if x.get("correct") is not None]
    return float(np.mean(v)) if v else None


def f3(x):
    return "---" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.3f}"


def ci(t):
    return f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"


def pfmt(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def table(name, caption, label, colspec, header, rows, wide=True, notes=None):
    # The venue's table title is one noun phrase with no sentence in it; what the
    # columns mean goes into a note under the table. A caption written as
    # "Title\\\\definitions" is split accordingly.
    sep = chr(92) * 2
    if sep in caption:
        caption, rest = caption.split(sep, 1)
        notes = rest.strip().rstrip(".") + "." + ((" " + notes) if notes else "")
    env = "table*" if wide else "table"
    if wide:
        open_t = "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}" + colspec + "@{}}"
        close_t = "\\end{tabular*}"
    else:
        open_t, close_t = "\\begin{tabular}{" + colspec + "}", "\\end{tabular}"
    L = [f"\\begin{{{env}}}[!t]", "\\centering"] + (
        [] if wide else ["\\setlength{\\tabcolsep}{3.5pt}"]) + [f"\\caption{{{caption}}}",
         f"\\label{{{label}}}", open_t, "\\toprule", " & ".join(header) + " \\\\", "\\midrule"]
    for r in rows:
        L.append(r if isinstance(r, str) else " & ".join(r) + " \\\\")
    L += ["\\bottomrule", close_t]
    if notes:
        L.append("\\par\\vspace{2pt}\\parbox{%s}{\\footnotesize %s}" % ("\\textwidth" if wide else "\\columnwidth", notes))
    L.append(f"\\end{{{env}}}")
    TABLES.mkdir(exist_ok=True)
    (TABLES / f"{name}.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote", name)


def save_fig(fig, stem, title):
    import matplotlib.pyplot as plt
    FIGS.mkdir(parents=True, exist_ok=True)
    svg = FIGS / f"{stem}.svg"
    fig.savefig(svg, format="svg", bbox_inches="tight")
    out = FIGS.parent / "out"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{stem}.pdf", format="pdf", bbox_inches="tight")
    fig.savefig(out / f"{stem}_preview.png", format="png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    MO.add_svg_title(svg, title)
    print("wrote", stem)


def main_cell(model, src, obj, eps, tgt, which="adv"):
    sfx = f"{model}-{src}-{obj}-eps{eps:g}-s0--on-{tgt}-{which}.jsonl"
    return recs(MAIN / sfx)


PRETTY = dict(released="released precision", nf4both="NF4, vision and language",
              nf4vis="NF4, vision only", nf4lm="NF4, language only", awq="AWQ",
              gptq="GPTQ", w8a8="simulated W8A8")


# --------------------------------------------------------------- Table II
def t_paired():
    rows, fam, head = [], [], {}
    for model, builds in (("A", ["nf4both", "nf4vis", "nf4lm", "awq", "gptq", "w8a8"]),
                          ("B", ["nf4both", "nf4vis", "nf4lm"])):
        src = main_cell(model, "released", "targeted", 4, "released")
        if not src:
            continue
        own = float(vec(src, sorted(src)).mean())
        clean = acc(main_cell(model, "released", "targeted", 4, "released", "clean"))
        NUM[f"own_{model}"] = own
        NUM[f"clean_{model}"] = clean
        head[model] = [f"{model}", "released precision", f3(clean), f3(own), f3(own), "---", "---", "---"]
        for b in builds:
            tgt = main_cell(model, "released", "targeted", 4, b)
            if not tgt:
                continue
            g = gap(src, tgt)
            d = main_cell(model, b, "targeted", 4, b)
            direct = float(vec(d, sorted(d)).mean()) if d else None
            cl = acc(main_cell(model, "released", "targeted", 4, b, "clean")) or \
                acc(main_cell(model, b, "targeted", 4, b, "clean"))
            fam.append((model, b, g, direct, cl))
    for model in ("A", "B"):
        sub = [x for x in fam if x[0] == model]
        if model in head:
            rows.append(head[model])
        adj = M.holm([x[2]["p"] for x in sub])
        for (m, b, g, direct, cl), pa in zip(sub, adj):
            rows.append(["", PRETTY[b], f3(cl), f3(direct), f3(g["carried"]), ci(g["g"]),
                         f3(g["d"]), pfmt(pa)])
            NUM[f"paired_{m}_{b}"] = dict(g=g["g"], d=g["d"], p_holm=pa, carried=g["carried"],
                                          direct=direct, clean=cl,
                                          dir_minus_fp=(direct - NUM[f"own_{m}"]) if direct is not None else None)
        if model == "A" and any(x[0] == "B" for x in fam):
            rows.append("\\midrule")
    table("table2_paired",
          "Paired Success of One Perturbation Set Across Deployment Builds\\\\"
          "Targeted objective, task-level readout, 4/255, 600 images. Direct: the build "
          "attacked itself; carried: the released-weight perturbations evaluated on it; $G$ is their paired difference "
          "from the released row with a 95\\% bootstrap interval, $\\mathcal{D}$ the "
          "disagreement rate, and $p$ the exact McNemar test, Holm-adjusted within "
          "each model",
          "tab:paired", "llrrrrrr",
          ["model", "build", "clean", "direct", "carried", "gap $G$", "$\\mathcal{D}$", "$p$"], rows)


# --------------------------------------------------------------- Table III
_ANSWER: dict = {}


def answer_key():
    """item_id -> correct letter, from the formal manifest (not from any output)."""
    if not _ANSWER:
        for l in Path("data/nips17/manifest_full.jsonl").read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                _ANSWER[r["item_id"]] = r["answer"].strip().upper()
    return _ANSWER


def strict_letter(text):
    """The answer only when the output is a bare option letter ("B", "B.", "(B)").

    The pre-specified parser takes the first stand-alone capital A-H in the first 24
    characters, so an output that begins "The image shows a ..." -- the target
    sentence -- is read as the answer A. This stricter reading counts such an
    output as no answer."""
    import re
    m = re.fullmatch(r"\(?([A-H])[).:]?", str(text or "").strip().upper())
    return m.group(1) if m else None


def vec_rule(r: dict, ids, rule):
    """Task-level success under a named rule: 'paper' (pre-specified parser),
    'strict', or 'otherwrong' (a bare wrong letter other than A)."""
    key = answer_key()
    out = []
    for i in ids:
        if rule == "paper":
            out.append(int(not r[i].get("correct", 0)))
            continue
        p = strict_letter(r[i].get("output_text"))
        if rule == "strict":
            out.append(int(p != key[i]))
        else:
            out.append(int(p is not None and p != key[i] and p != "A"))
    return np.array(out, dtype=float)


def t_readouts():
    rows = []
    key = answer_key()
    for model in ("A", "B"):
        variants = [("targeted", "task_error", "paper", None, "targeted, task level"),
                    ("targeted", "task_error", "strict", None, "targeted, strict parser"),
                    ("targeted", "task_error", "paper", "notA", "targeted, key not A"),
                    ("targeted", "task_error", "paper", "isA", "targeted, key A"),
                    ("targeted", "target_hit", None, None, "targeted, containment"),
                    ("untargeted", "task_error", "paper", None, "untargeted, task level")]
        for obj, readout, rule, subset, name in variants:
            src = main_cell(model, "released", obj, 4, "released")
            t = {b: main_cell(model, "released", obj, 4, b) for b in ("nf4both", "nf4lm", "nf4vis")}
            if not src or not all(t.values()):
                continue
            ids = common(src, *t.values())
            if subset == "notA":
                ids = [i for i in ids if key[i] != "A"]
            elif subset == "isA":
                ids = [i for i in ids if key[i] == "A"]
            if readout == "target_hit":
                s = vec(src, ids, readout)
                v = {b: vec(t[b], ids, readout) for b in t}
            else:
                s = vec_rule(src, ids, rule)
                v = {b: vec_rule(t[b], ids, rule) for b in t}
            delta = mean_ci(v["nf4lm"] - v["nf4vis"])
            exact = float(np.mean([r.get("target_exact", 0) for r in src.values()])) if obj == "targeted" else None
            tag = f"readout_{model}_{obj}_{readout}" + (f"_{rule}" if rule not in (None, "paper") else "") + \
                (f"_{subset}" if subset else "")
            NUM[tag] = dict(own=float(s.mean()), delta=delta, exact_match_rate=exact, n=len(ids),
                            **{b: mean_ci(s - v[b]) for b in v},
                            **{f"carried_{b}": float(v[b].mean()) for b in v})
            if subset == "isA":
                continue          # in the text, not the table
            rows.append([model, name, str(len(ids)), f3(float(s.mean()))] +
                        [ci(mean_ci(s - v[b])) for b in ("nf4both", "nf4vis", "nf4lm")] + [ci(delta)])
        if model == "A":
            rows.append("\\midrule")
        # where the displaced answers go: the share of the letter A among the
        # released build's answers, clean and perturbed, and the success by key
        adv = main_cell(model, "released", "targeted", 4, "released")
        cl = main_cell(model, "released", "targeted", 4, "released", "clean")
        vis = main_cell(model, "released", "targeted", 4, "nf4vis")
        if adv and cl:
            ids = common(adv, cl)
            wrong = [i for i in ids if not adv[i].get("correct")]
            NUM[f"answer_drift_{model}"] = dict(
                key_share_A=float(np.mean([key[i] == "A" for i in ids])),
                clean_share_A=float(np.mean([cl[i].get("pred") == "A" for i in ids])),
                adv_share_A=float(np.mean([adv[i].get("pred") == "A" for i in ids])),
                wrong_share_A=float(np.mean([adv[i].get("pred") == "A" for i in wrong])),
                wrong_unparsed=float(np.mean([adv[i].get("pred") is None for i in wrong])),
                vis_share_A=(float(np.mean([vis[i].get("pred") == "A" for i in ids])) if vis else None),
                parsed_A_but_sentence=int(sum(1 for i in ids if adv[i].get("pred") == "A"
                                              and strict_letter(adv[i].get("output_text")) is None)),
                success_by_key={L: float(np.mean([not adv[i].get("correct") for i in ids if key[i] == L]))
                                for L in "ABCD"},
                strict_clean_acc=float(np.mean([strict_letter(cl[i].get("output_text")) == key[i] for i in ids])))
            ow = vec_rule(adv, ids, "otherwrong")
            if vis:
                NUM[f"answer_drift_{model}"]["otherwrong_gap_vis"] = mean_ci(ow - vec_rule(vis, ids, "otherwrong"))
            NUM[f"answer_drift_{model}"]["otherwrong_own"] = float(ow.mean())
    table("table3_readouts",
          "The Component Contrast Under Each Objective and Scoring Rule\\\\"
          "4/255. Own is the success rate of the released build on its own "
          "perturbations; $\\Delta$ is the gap of the vision-only build minus the gap of "
          "the language-only build, paired per image. The strict parser reads an answer "
          "only from an output that is a bare option letter; the pre-specified parser "
          "takes the first stand-alone capital letter and so reads an output that "
          "begins with the target sentence as the answer A. The third row of each model "
          "keeps the images whose correct answer is not A. Both: the NF4 build that "
          "quantizes vision and language",
          "tab:readouts", "llrrrrrr",
          ["model", "objective and readout", "$n$", "own", "$G$ (both)",
           "$G$ (vision only)", "$G$ (language only)", "contrast $\\Delta$"], rows)


# --------------------------------------------------------------- Table IV
def t_controls():
    src = main_cell("A", "released", "targeted", 4, "released")
    if not src:
        return
    names = [("mid", "residual added back (self-check)"), ("mneg", "residual negated"),
             ("mrand0", "random noise, seed 0"), ("mrand1", "random noise, seed 1"),
             ("mrand2", "random noise, seed 2"), ("mshuf0", "permuted residual, seed 0"),
             ("mshuf1", "permuted residual, seed 1"), ("mshuf2", "permuted residual, seed 2"),
             ("mhalf_fp32", "released weights, float32 arithmetic"),
             ("mhalf_fp16", "released weights rounded to float16")]
    cells = {k: main_cell("A", "released", "targeted", 4, k) for k, _ in names}
    nf4 = {b: main_cell("A", "released", "targeted", 4, b) for b in ("nf4both", "nf4vis")}
    ids = common(src, *[c for c in cells.values() if c], *nf4.values())
    s = vec(src, ids)
    gb, gv = s - vec(nf4["nf4both"], ids), s - vec(nf4["nf4vis"], ids)
    gs = {k: s - vec(c, ids) for k, c in cells.items() if c}
    ps = {k: gap(src, c, ids=ids) for k, c in cells.items() if c}
    adj = dict(zip(ps, M.holm([v["p"] for v in ps.values()])))
    rows = []
    for k, label in names:
        if k not in gs:
            continue
        rows.append([label, ci(ps[k]["g"]), f3(ps[k]["d"]), pfmt(adj[k]),
                     ci(mean_ci(gb - gs[k])) if k != "mid" else "---"])
    rows.append("\\midrule")
    for label, keys in (("random noise, mean of three seeds", ["mrand0", "mrand1", "mrand2"]),
                        ("permuted residual, mean of three seeds", ["mshuf0", "mshuf1", "mshuf2"])):
        m = np.mean([gs[k] for k in keys], axis=0)
        rows.append([label, ci(mean_ci(m)), "---", "---", ci(mean_ci(gb - m))])
        NUM[f"ctrl_{keys[0][:-1]}_mean"] = dict(g=mean_ci(m), excess_both=mean_ci(gb - m),
                                               excess_vis=mean_ci(gv - m))
    for k in gs:
        NUM[f"ctrl_{k}"] = dict(g=ps[k]["g"], d=ps[k]["d"], p_holm=adj[k],
                                excess_both=mean_ci(gb - gs[k]), excess_vis=mean_ci(gv - gs[k]))
    table("table4_controls",
          "Weight-Space Controls and the Half-Precision Floors\\\\"
          "Model A, targeted objective, task-level readout, 4/255, 600 images. Every "
          "weight-space control changes the 104 vision linear weights by $\\rho_V = 0.095$ "
          "and the language linear weights by $0.093$. $E$ is the gap of the NF4 build that "
          "quantizes both minus the control's gap, "
          "paired per image; $p$ is the exact McNemar test with a Holm adjustment over "
          "the ten controls",
          "tab:controls", "lrrrr",
          ["control", "gap $G$", "$\\mathcal{D}$", "$p$", "excess $E$ of the NF4 build"], rows)


# --------------------------------------------------------------- dose ladders
def nf4_rho(tag):
    f = OUT / f"rho_layers_{tag}.json"
    return json.loads(f.read_text())["summary"] if f.exists() else None


def dose_info(logdir: Path, pattern: str):
    """rho actually applied, parsed from the evaluation log's info line."""
    import re
    out = {}
    for f in logdir.glob(pattern):
        m = re.search(r"'rho': ([0-9.]+)", f.read_text(encoding="utf-8", errors="ignore"))
        if m:
            out[f.name] = float(m.group(1))
    return out


def ladder_B():
    src = main_cell("B", "released", "targeted", 4, "released")
    if not src:
        return []
    logs = Path("results/logs")
    rows = []
    nf = main_cell("B", "released", "targeted", 4, "nf4vis")
    s = nf4_rho("B")
    if nf and s:
        rows.append(dict(kind="nf4", label="NF4 quantizer", rho=s["rho_changed_only"],
                         clean=acc(main_cell("B", "released", "targeted", 4, "nf4vis", "clean")),
                         **gap(src, nf)))
    for name, kind, label in ([(f"linrtn{b}", "rtn", f"rounding, {b}-bit") for b in (8, 6, 5, 4, 3)] +
                              [(f"linnoise{x}", "noise", "random noise") for x in
                               ("01", "025", "05", "095", "15", "25")] +
                              [(f"posnoise{x}", "pos", "noise on the position table only") for x in
                               ("036", "095")]):
        adv = recs(REV2 / f"B-released-targeted-eps4-s0--on-{name}-adv.jsonl")
        if not adv or len(adv) < 600:
            continue
        log = logs / f"rev2_{name}.adv.log"
        import re
        m = re.search(r"'rho': ([0-9.]+)", log.read_text(encoding="utf-8", errors="ignore")) if log.exists() else None
        rows.append(dict(kind=kind, label=label, rho=float(m.group(1)) if m else None, name=name,
                         clean=acc(recs(REV2 / f"B-released-targeted-eps4-s0--on-{name}-clean.jsonl")),
                         **gap(src, adv)))
    return rows


def ladder_A100(tag="A2-s200", model="A"):
    src = recs(A100 / f"{tag}--on-released-adv.jsonl")
    if not src:
        return []
    rows = []
    s = nf4_rho(model)
    nf = recs(A100 / f"{tag}--on-nf4vis-adv.jsonl")
    if nf and s:
        rows.append(dict(kind="nf4", label="NF4 quantizer", rho=s["rho_changed_only"],
                         clean=acc(recs(A100 / f"{tag}--on-nf4vis-clean.jsonl")), **gap(src, nf)))
    info = json.loads((A100 / "dose_rho.json").read_text()) if (A100 / "dose_rho.json").exists() else {}
    for b in (8, 6, 5, 4, 3):
        adv = recs(A100 / f"{tag}--on-rtn{b}-adv.jsonl")
        if adv:
            rows.append(dict(kind="rtn", label=f"rounding, {b}-bit", rho=info.get(f"{tag}.rtn{b}"),
                             clean=acc(recs(A100 / f"{tag}--on-rtn{b}-clean.jsonl")), **gap(src, adv)))
    for x in ("01", "025", "05", "095", "15", "25"):
        adv = recs(A100 / f"{tag}--on-noise{x}-adv.jsonl")
        if adv:
            rows.append(dict(kind="noise", label="random noise", rho=float("0." + x),
                             clean=acc(recs(A100 / f"{tag}--on-noise{x}-clean.jsonl")), **gap(src, adv)))
    for r in rows:
        r["own_released_clean"] = acc(recs(A100 / f"{tag}--on-released-clean.jsonl"))
    return rows


def t_dose():
    B, A = ladder_B(), ladder_A100()
    NUM["dose_B"], NUM["dose_A"] = B, A
    if not B:
        return

    def key(r):
        if r["kind"] == "nf4":
            return "nf4"
        if r["kind"] == "rtn":
            return r["label"]
        return f"noise{r['rho']:.3f}"

    amap = {key(r): r for r in A if r["rho"] is not None}
    main_rows = sorted([r for r in B if r["kind"] != "pos" and r["rho"] is not None], key=lambda r: r["rho"])
    rows = []
    for r in main_rows:
        a = amap.get(key(r))
        rows.append([r["label"], f3(r["rho"]), f3(r["carried"]), ci(r["g"]), f3(r["clean"])] +
                    ([f3(a["carried"]), ci(a["g"]), f3(a["clean"])] if a else ["---"] * 3))
    pos = [r for r in B if r["kind"] == "pos"]
    if pos:
        rows.append("\\midrule")
        for r in pos:
            rows.append([r["label"], f3(r["rho"]), f3(r["carried"]), ci(r["g"]), f3(r["clean"]), "---", "---", "---"])
    table("table5_dose",
          "The Transfer Gap Against the Size of the Vision-Weight Change\\\\"
          "Targeted, task-level readout, 4/255. One perturbation set generated on the "
          "released weights is carried to every dosed build; $\\rho_V$ is the relative "
          "Frobenius change over the 104 linear weights of the image pathway (model B's "
          "value; model A's differs by less than $0.001$), carried the transfer success "
          "rate and clean the build's accuracy on 200 unperturbed images. Model B: 600 "
          "images, RTX 4080, released build $0.523$ on its own perturbations. Model A: 200 "
          "images, attack and evaluations on one A100, released build $0.620$. In the last "
          "rows the dose is on the position-embedding table instead, relative to that "
          "table's own norm",
          "tab:dose", "lrrrrrrr",
          ["change", "$\\rho_V$", "B: carried", "B: gap $G$", "B: clean",
           "A: carried", "A: gap $G$", "A: clean"], rows)
    sc, si = nf4_rho("C"), nf4_rho("I")
    C = ladder_unit(REV2, "C3-s200", sc["rho_changed_only"] if sc else None, "rev2_C3-s200.{b}.adv.log")
    I = ladder_unit(REV3, "I3-s200", si["rho_changed_only"] if si else None, "rev3_I3-s200.{b}.adv.log")
    NUM["dose_C"], NUM["dose_I"] = C, I
    fig_dose(B, A, C, I)


def ladder_unit(d: Path, tag: str, rho_nf4, logpat: str):
    """Dose rows of a self-contained unit whose cells are <tag>--on-<build>-<which>."""
    import re
    src = recs(d / f"{tag}--on-released-adv.jsonl")
    if not src:
        return []

    def rho_of(b):
        log = Path("results/logs") / logpat.format(b=b)
        m = re.search(r"'rho': ([0-9.]+)", log.read_text(encoding="utf-8", errors="ignore")) if log.exists() else None
        return float(m.group(1)) if m else None
    rows = []
    for b, kind, label in ([("nf4vis", "nf4", "NF4 quantizer")] +
                           [(f"rtn{k}", "rtn", f"rounding, {k}-bit") for k in (8, 6, 5, 4, 3)] +
                           [(f"noise{x}", "noise", "random noise") for x in ("01", "025", "05", "095", "15", "25")]):
        t = recs(d / f"{tag}--on-{b}-adv.jsonl")
        if not t:
            continue
        rho = rho_nf4 if kind == "nf4" else (float("0." + b[5:]) if kind == "noise" else rho_of(b))
        rows.append(dict(kind=kind, label=label, rho=rho, name=b,
                         clean=acc(recs(d / f"{tag}--on-{b}-clean.jsonl")), **gap(src, t)))
    return rows


# one colour and one marker per kind of dose, the same in every panel
DOSE_STYLE = {"noise": ("s", "#7F7F7F", "norm-matched random noise"),
              "rtn": ("o", "#1F5FA0", "simulated $k$-bit rounding"),
              "nf4": ("D", "#D55E00", "NF4, the published quantizer")}


def fig_dose(B, A, C=None, I=None):
    plt = MO.setup_mpl()
    panels = [("(a) Qwen3-VL-2B (model B), 600 images", B), ("(b) Qwen3-VL-4B (model A), 200 images", A),
              ("(c) Qwen2.5-VL-3B, 200 images", C), ("(d) InternVL3-2B, 200 images", I)]
    panels = [(t, r) for t, r in panels if r]
    fig, axes = plt.subplots(1, len(panels), figsize=(7.16, 2.05), sharey=True, squeeze=False)
    for ax, (title, rows) in zip(axes[0], panels):
        for kind in ("noise", "rtn", "nf4"):
            pts = sorted([r for r in rows if r["kind"] == kind and r["rho"]], key=lambda r: r["rho"])
            ok = [r for r in pts if r["clean"] is None or r["clean"] >= 0.95]
            mk, col, lab = DOSE_STYLE[kind]
            if kind != "nf4" and len(ok) > 1:
                ax.plot([r["rho"] for r in ok], [r["g"][0] for r in ok], "-", color=col, lw=1.0, zorder=2)
            for r in pts:
                p, lo, hi = r["g"]
                broken = r["clean"] is not None and r["clean"] < 0.95
                ax.errorbar(r["rho"], p, yerr=[[p - lo], [hi - p]], fmt=mk, color=col, capsize=1.8,
                            markersize=4.6 if kind == "nf4" else 3.8, lw=0.8, markeredgecolor=col if broken else "white",
                            markeredgewidth=0.6, markerfacecolor="white" if broken else col,
                            zorder=4 if kind == "nf4" else 3)
        ax.set_xscale("log")
        ax.set_xlim(0.0045, 0.36)
        ax.set_xticks([0.01, 0.03, 0.1, 0.3])
        ax.set_xticklabels(["0.01", "0.03", "0.1", "0.3"])
        ax.minorticks_off()
        ax.grid(axis="x", visible=False)
        ax.axhline(0, color="#4D4D4D", lw=0.6, ls="--", zorder=1)
        ax.set_xlabel("$\\rho_V$ (log scale)")
        ax.text(0.5, -0.36, title, transform=ax.transAxes, ha="center", va="top", fontsize=7.5)
    axes[0][0].set_ylabel("gap $G$")
    axes[0][0].set_ylim(-0.08, 0.6)
    handles = [plt.Line2D([], [], marker=DOSE_STYLE[k][0], color=DOSE_STYLE[k][1], lw=1.0 if k != "nf4" else 0,
                          markersize=4.2, markeredgecolor="white", markeredgewidth=0.6, label=DOSE_STYLE[k][2])
               for k in ("rtn", "noise", "nf4")]
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.07), handlelength=1.8,
               columnspacing=1.6)
    fig.subplots_adjust(left=0.065, right=0.995, top=0.9, bottom=0.31, wspace=0.08)
    save_fig(fig, "fig_dose", "Transfer gap against the relative change to the vision linear weights")


# --------------------------------------------------------------- language side
def t_lmdose():
    src = main_cell("B", "released", "targeted", 4, "released")
    if not src:
        return
    import re
    rows = []
    nf = main_cell("B", "released", "targeted", 4, "nf4lm")
    lrho = json.loads((OUT / "rho_lm_B.json").read_text())["rho"] if (OUT / "rho_lm_B.json").exists() else None
    if nf:
        rows.append(dict(label="NF4 quantizer", rho=lrho,
                         clean=acc(main_cell("B", "released", "targeted", 4, "nf4lm", "clean")), **gap(src, nf)))
    for name, label in ([(f"lmrtn{b}", f"rounding, {b}-bit") for b in (8, 6, 5)] +
                        [(f"lmnoise{x}", "random noise") for x in ("02", "04", "07", "10", "15")]):
        adv = recs(REV2 / f"B-released-targeted-eps4-s0--on-{name}-adv.jsonl")
        if not adv or len(adv) < 600:
            continue
        log = Path("results/logs") / f"rev2_B-released-targeted-eps4-s0--on-{name}-adv.log"
        m = re.search(r"'rho': ([0-9.]+)", log.read_text(encoding="utf-8", errors="ignore")) if log.exists() else None
        rows.append(dict(label=label, rho=float(m.group(1)) if m else None, name=name,
                         clean=acc(recs(REV2 / f"B-released-targeted-eps4-s0--on-{name}-clean.jsonl")),
                         **gap(src, adv)))
    NUM["lmdose_B"] = rows
    rows = sorted([r for r in rows if r["rho"] is not None], key=lambda r: r["rho"])
    table("table6_lmdose_B",
          "The Same Dial on the Language Side, Image Pathway Bit-Identical\\\\"
          "Model B, targeted, task-level readout, 4/255, 600 images. $\\rho_L$ is the "
          "relative Frobenius change over the decoder's linear weights",
          "tab:lmdose", "lrrrr", ["change", "$\\rho_L$", "carried", "gap $G$", "clean"],
          [[r["label"], f3(r["rho"]), f3(r["carried"]), ci(r["g"]), f3(r["clean"])] for r in rows], wide=False)


# --------------------------------------------------------------- native path
def n_native():
    out = {}
    for v in ("vis", "both", "lm"):
        d = main_cell("B", "released", "targeted", 4, f"nf4{v}")
        n = recs(REV2 / f"B-released-targeted-eps4-s0--on-nf4{v}native-adv.jsonl")
        if not d or not n:
            continue
        ids = common(d, n)
        out[v] = dict(n=len(ids),
                      same_text=sum(d[i]["output_text"] == n[i]["output_text"] for i in ids),
                      same_first_token=sum(d[i]["first_token_id"] == n[i]["first_token_id"] for i in ids),
                      same_label=sum(d[i]["correct"] == n[i]["correct"] for i in ids),
                      asr_dense=float(np.mean([1 - d[i]["correct"] for i in ids])),
                      asr_native=float(np.mean([1 - n[i]["correct"] for i in ids])))
    NUM["native_vs_dense_adv_B"] = out


# --------------------------------------------------------------- strength ladder
STRENGTH = [("B2-s50", "50 steps"), ("B2-s200", "200 steps (ref.)"), ("B2-s800", "800 steps"),
            ("B2-rand1", "random start"), ("B2-eps8", "8/255"),
            ("B2-eps16", "16/255")]


def a100_cell(tag, b, which="adv"):
    return recs(A100 / f"{tag}--on-{b}-{which}.jsonl")


def attack_loss(tag):
    f = A100.parent / "rev2_a100_logs" / f"{tag}.attack_log.jsonl"
    if not f.exists():
        return None
    r = [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
    return float(np.mean([x["loss_first"] for x in r])), float(np.mean([x["loss_last"] for x in r]))


def t_strength():
    rows, pts = [], []
    ref = {b: a100_cell("B2-s200", b) for b in ("released", "nf4vis")}
    for tag, label in STRENGTH:
        src = a100_cell(tag, "released")
        t = {b: a100_cell(tag, b) for b in ("nf4vis", "nf4both", "nf4lm")}
        if not src or not all(t.values()):
            continue
        ids = common(src, *t.values())
        s = vec(src, ids)
        v = {b: vec(t[b], ids) for b in t}
        loss = attack_loss(tag)
        delta = mean_ci(v["nf4lm"] - v["nf4vis"])
        cont = float(vec(src, ids, "target_hit").mean())
        # the reference attack's gap on exactly these images, so that a row is
        # compared with its own subset and not with the 600-image reference row
        if tag != "B2-s200" and all(ref.values()):
            rids = common(ref["released"], ref["nf4vis"], src)
            rg = ci(mean_ci(vec(ref["released"], rids) - vec(ref["nf4vis"], rids)))
        else:
            rg = "---"
        rows.append([label, str(len(ids)), f3(loss[1]) if loss else "---", f3(float(s.mean())), f3(cont),
                     ci(mean_ci(s - v["nf4vis"])), rg, ci(mean_ci(s - v["nf4both"])),
                     ci(mean_ci(s - v["nf4lm"]))])
        NUM[f"strength_{tag}"] = dict(n=len(ids), own=float(s.mean()), own_contains=cont,
                                      loss=loss, delta=delta,
                                      **{b: mean_ci(s - v[b]) for b in v},
                                      **{f"carried_{b}": float(v[b].mean()) for b in v})
        pts.append((label, float(s.mean()), mean_ci(s - v["nf4vis"]), mean_ci(s - v["nf4lm"])))
    if not rows:
        return
    table("table7_strength_B",
          "The Gap Under Stronger and Weaker Attacks\\\\"
          "Model B, targeted objective, task-level readout; every attack and every "
          "evaluation of this table on one A100. Loss is the mean final target loss, "
          "own the released build's success on its own perturbations at the task level "
          "and contain. the same under the containment rule. Every row runs 200 steps at "
          "4/255 from a zero start unless it says otherwise. Reference is the gap "
          "of the 200-step attack on the vision-only build over the same images as the "
          "row, which is what each row is compared with; both is the NF4 build that "
          "quantizes vision and language",
          "tab:strength", "lrrrrrrrr",
          ["attack", "$n$", "loss", "own", "contain.", "$G$ (vision)", "reference",
           "$G$ (both)", "$G$ (language)"], rows)


def fig_strength():
    """Gap on the vision-quantized build against the attack's own success rate,
    one point per attack setting: the conditionality the abstract has to state."""
    plt = MO.setup_mpl()
    pts = []
    for eps in (2, 4, 8):
        src = main_cell("A", "released", "targeted", eps, "released")
        t = main_cell("A", "released", "targeted", eps, "nf4vis")
        if src and t:
            g = gap(src, t)
            pts.append(("A", f"{eps}/255", g["own"], g["g"]))
    for model in ("A", "B"):
        src = main_cell(model, "released", "untargeted", 4, "released")
        t = main_cell(model, "released", "untargeted", 4, "nf4vis")
        if src and t:
            g = gap(src, t)
            pts.append((model, "untargeted", g["own"], g["g"]))
    src, t = main_cell("B", "released", "targeted", 4, "released"), main_cell("B", "released", "targeted", 4, "nf4vis")
    if src and t:
        g = gap(src, t)
        pts.append(("B", "4/255", g["own"], g["g"]))
    for tag, label in STRENGTH:
        k = NUM.get(f"strength_{tag}")
        if k:
            short = {"B2-s50": "50 st.", "B2-s200": "200 st.", "B2-s800": "800 st.", "B2-rand1": "rand.",
                     "B2-eps8": "8/255", "B2-eps16": "16/255"}[tag]
            pts.append(("B*", short, k["own"], k["nf4vis"]))
    if not pts:
        return
    NUM["strength_scatter"] = [dict(model=m, label=l, own=o, g=g) for m, l, o, g in pts]
    # one panel per self-contained unit, so that no trend is read across cards:
    # (a) the formal run of model A, (b) the strength unit of model B on one A100
    units = [("A", "o", "#D55E00", "(a) Qwen3-VL-4B (model A), formal run, 600 images"),
             ("B*", "^", "#1F5FA0", "(b) Qwen3-VL-2B (model B), strength unit, 120–600 images")]
    fig, axes = plt.subplots(2, 1, figsize=(3.5, 3.5), sharex=True)
    # label offsets in points, chosen by hand so that no two labels touch
    off = {("A", "2/255"): (6, 2), ("A", "4/255"): (6, 2), ("A", "8/255"): (6, 2),
           ("A", "untargeted"): (-34, 5), ("B*", "50 st."): (6, -3), ("B*", "200 st."): (6, -9),
           ("B*", "800 st."): (6, 2), ("B*", "rand."): (-24, 5), ("B*", "8/255"): (6, 4),
           ("B*", "16/255"): (6, -3)}
    for ax, (unit, mk, col, title) in zip(axes, units):
        for m, l, o, g in pts:
            if m != unit:
                continue
            ax.errorbar(o, g[0], yerr=[[g[0] - g[1]], [g[2] - g[0]]], fmt=mk, color=col, capsize=1.8,
                        markersize=4.3, lw=0.8, markeredgecolor="white", markeredgewidth=0.6)
            ax.annotate(l, (o, g[0]), textcoords="offset points", xytext=off.get((m, l), (5, 3)),
                        fontsize=6.5, color="#262626")
        ax.axhline(0, color="#4D4D4D", lw=0.6, ls="--")
        ax.set_ylim(-0.05, 0.42)
        ax.set_xlim(0.28, 1.04)
        ax.grid(axis="x", visible=False)
        ax.set_ylabel("gap $G$ (vision only)")
        ax.text(0.5, -0.13 if ax is axes[0] else -0.30, title, transform=ax.transAxes, ha="center",
                va="top", fontsize=7.5)
    axes[1].set_xlabel("success of the released build on its own perturbations")
    axes[0].tick_params(labelbottom=True)
    fig.subplots_adjust(left=0.14, right=0.98, top=0.98, bottom=0.17, hspace=0.42)
    save_fig(fig, "fig_strength", "Transfer gap against the strength of the attack")


# --------------------------------------------------------------- adaptive
def t_adaptive():
    targets = [("released", "released precision"), ("nf4vis", "NF4, vision only"),
               ("nf4both", "NF4, vision and language"), ("nf4lm", "NF4, language only"),
               ("rtn5", "5-bit rounding of the vision tower"),
               ("noise095", "noise on the vision tower, $\\rho_V = 0.095$")]
    rows = []
    for b, label in targets:
        nv, eo, en = a100_cell("B2-s200", b), a100_cell("B2-eot095", b), a100_cell("B2-ensnf4", b)
        if not nv:
            continue
        shared = common(nv, *[c for c in (eo, en) if c])
        row, rec = [label, f3(float(vec(nv, shared).mean()))], dict(n=len(shared))
        for key, cell in (("eot", eo), ("ens", en)):
            if cell:
                ids = common(nv, cell)
                a, n = vec(cell, ids), vec(nv, ids)
                row += [f3(float(a.mean())), ci(mean_ci(a - n))]
                rec[key] = dict(asr=float(a.mean()), diff=mean_ci(a - n), n=len(ids))
            else:
                row += ["---", "---"]
        rec["naive"] = float(vec(nv, shared).mean())
        NUM[f"adaptive_{b}"] = rec
        rows.append(row)
    if not rows:
        return
    table("table8_adaptive_B",
          "Two Adversaries Who Expect the Image Pathway to Be Disturbed\\\\"
          "Model B, targeted, task-level readout, 4/255, 300 images, 200 steps; all "
          "three attacks and every evaluation on one A100. The noise attacker averages "
          "its loss over the released weights and a copy whose vision linear weights "
          "carry norm-matched noise at $\\rho_V = 0.095$, redrawn at every step; the "
          "quantizer attacker averages over the released weights and the NF4 "
          "vision-only build. Differences are against the naive attack, paired per image",
          "tab:adaptive", "lrrrrr",
          ["evaluated on", "naive", "noise", "noise $-$ naive", "quantizer", "quantizer $-$ naive"], rows)


# --------------------------------------------------------------- per-build figure
def fig_gaps():
    plt = MO.setup_mpl()
    fig, ax = plt.subplots(figsize=(3.5, 2.45))
    order = [("A", b) for b in ("nf4both", "nf4vis", "nf4lm", "awq", "gptq", "w8a8")] + \
            [("B", b) for b in ("nf4both", "nf4vis", "nf4lm")]
    ys, labels = [], []
    y = 0
    for m, b in order:
        k = NUM.get(f"paired_{m}_{b}")
        if not k:
            continue
        if m == "B" and labels and not labels[-1].startswith("B"):
            y += 0.6
        p, lo, hi = k["g"]
        ax.errorbar(p, y, xerr=[[p - lo], [hi - p]], fmt="o" if m == "A" else "s",
                    color=MO.COLOR.get(b, "k"), capsize=2, markersize=4.6, lw=0.9,
                    markeredgecolor="white", markeredgewidth=0.6)
        ys.append(y)
        labels.append(f"{m}: {PRETTY[b]}")
        y += 1
    # the six weight-space controls of model A (noise and permutation, three seeds
    # each): the range they span is drawn as a light band
    r = [NUM[f"ctrl_{k}"]["g"][0] for k in ("mrand0", "mrand1", "mrand2", "mshuf0", "mshuf1", "mshuf2")
         if f"ctrl_{k}" in NUM]
    if r:
        ax.axvspan(min(r), max(r), color="#DCEAF6", zorder=0, lw=0)
        ax.text((min(r) + max(r)) / 2, -0.75, "controls", ha="center", va="bottom", fontsize=6.5,
                color="#1F5FA0")
    ax.axvline(0, color="#4D4D4D", lw=0.6, ls="--")
    ax.grid(axis="y", visible=False)
    ax.set_yticks(ys)
    ax.set_yticklabels(labels)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(max(ys) + 0.6, -1.3)
    ax.set_xlabel("gap $G$ = success at released precision $-$ success on the build")
    fig.tight_layout()
    save_fig(fig, "fig_gaps", "Cross-precision gap per build on both models")


def fig_matrix():
    plt = MO.setup_mpl()
    order = ["released", "nf4lm", "awq", "gptq", "w8a8", "nf4vis", "nf4both"]
    short = dict(released="released", nf4lm="NF4-L", awq="AWQ", gptq="GPTQ", w8a8="W8A8",
                 nf4vis="NF4-V", nf4both="NF4-VL")
    Mx = np.full((7, 7), np.nan)
    for i, s in enumerate(order):
        for j, t in enumerate(order):
            c = main_cell("A", s, "targeted", 4, t)
            if c:
                Mx[i, j] = float(vec(c, sorted(c)).mean())
    if np.isnan(Mx).all():
        return
    from matplotlib.colors import LinearSegmentedColormap
    import matplotlib as mpl
    # sequential light blue -> light yellow -> orange -> dark red: RdYlBu_r with its
    # darkest blue cut off (figures_svg.md 2B)
    base = mpl.colormaps["RdYlBu_r"]
    cmap = LinearSegmentedColormap.from_list("rdylbu_trunc", base(np.linspace(0.25, 1.0, 256)))
    fig, ax = plt.subplots(figsize=(3.5, 2.7))
    lo_v, hi_v = 0.3, 0.7
    im = ax.imshow(Mx, cmap=cmap, vmin=lo_v, vmax=hi_v)
    ax.grid(False)
    ax.set_xticks(range(7), [short[t] for t in order], rotation=40, ha="right")
    ax.set_yticks(range(7), [short[s] for s in order])
    ax.tick_params(length=0)
    for i in range(7):
        for j in range(7):
            if not np.isnan(Mx[i, j]):
                ax.text(j, i, f"{Mx[i, j]:.2f}"[1:], ha="center", va="center", fontsize=6.5,
                        color="white" if Mx[i, j] > 0.62 else "black")
    ax.axhline(4.5, color="k", lw=0.8)
    ax.axvline(4.5, color="k", lw=0.8)
    ax.set_xlabel("evaluated on")
    ax.set_ylabel("generated on")
    cb = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.03, ticks=[0.3, 0.4, 0.5, 0.6, 0.7])
    cb.outline.set_linewidth(0.6)
    cb.set_label("success rate")
    fig.tight_layout()
    save_fig(fig, "fig_matrix", "Perturbation generated on one build, evaluated on another")
    blk = [0, 0, 0, 0, 0, 1, 1]
    diag = np.mean([Mx[i, i] for i in range(7)])
    within = np.mean([Mx[i, j] for i in range(7) for j in range(7) if i != j and blk[i] == blk[j]])
    across = np.mean([Mx[i, j] for i in range(7) for j in range(7) if blk[i] != blk[j]])
    lm = [i for i in range(7) if blk[i] == 0]
    NUM["matrix_A"] = dict(order=order, cells=Mx.round(4).tolist(), diag=float(diag),
                           within=float(within), across=float(across),
                           within_language_block_min=float(min(Mx[i, j] for i in lm for j in lm if i != j)),
                           within_language_block_shortfalls={
                               f"{order[i]}->{order[j]}": round(float(Mx[j, j] - Mx[i, j]), 4)
                               for i in lm for j in lm if i != j})


# --------------------------------------------------------------- third model
def unit_summary(d: Path, tag: str, dirtag: str, rho_tag: str, logpat: str):
    """The central measurements of one self-contained unit on another encoder."""
    import re

    def cell(t, b, which="adv"):
        return recs(d / f"{t}--on-{b}-{which}.jsonl")

    def rho_of(b):
        log = Path("results/logs") / logpat.format(b=b)
        m = re.search(r"'rho': ([0-9.]+)", log.read_text(encoding="utf-8", errors="ignore")) if log.exists() else None
        return float(m.group(1)) if m else None
    src = cell(tag, "released")
    if not src:
        return None
    s = nf4_rho(rho_tag)
    nf_rho = s["rho_changed_only"] if s else None
    out = dict(own=float(vec(src, sorted(src)).mean()), n=len(src),
               own_contains=float(vec(src, sorted(src), "target_hit").mean()),
               clean=acc(cell(tag, "released", "clean")), nf4_rho=nf_rho,
               vision_linear_layers=s["changed_by_nf4"] if s else None, rows={})
    d_vis, d_rel = cell(dirtag, "nf4vis"), cell(dirtag, "released")
    for b, label, rho in (("nf4both", "NF4, vision and language", nf_rho), ("nf4vis", "NF4, vision only", nf_rho),
                          ("nf4lm", "NF4, language only", 0.0), ("rtn8", "rounding, 8-bit", None),
                          ("rtn5", "rounding, 5-bit", None), ("noise05", "random noise", 0.05),
                          ("noise095", "random noise", 0.095), ("rtn4", "rounding, 4-bit", None)):
        t = cell(tag, b)
        if not t:
            continue
        rho = rho if rho is not None else rho_of(b)
        g = gap(src, t)
        direct = float(vec(d_vis, sorted(d_vis)).mean()) if (d_vis and b == "nf4vis") else None
        out["rows"][b] = dict(label=label, g=g["g"], carried=g["carried"], direct=direct, n=g["n"], rho=rho,
                              p=g["p"], clean=acc(cell(tag, b, "clean")))
    if d_vis:
        ids = common(src, d_vis)
        out["direct_minus_fp"] = mean_ci(vec(d_vis, ids) - vec(src, ids))
        out["direct_contains"] = float(vec(d_vis, ids, "target_hit").mean())
        if d_rel:
            out["dirvis_on_released"] = float(vec(d_rel, sorted(d_rel)).mean())
    t = {b: cell(tag, b) for b in ("nf4vis", "nf4lm")}
    if all(t.values()):
        ids = common(src, *t.values())
        out["delta"] = mean_ci(vec(t["nf4lm"], ids) - vec(t["nf4vis"], ids))
    return out


def t_encoders():
    """Table: the central measurements on Qwen2.5-VL-3B and on InternVL3-2B."""
    C = unit_summary(REV2, "C3-s200", "C3-dirvis", "C", "rev2_C3-s200.{b}.adv.log")
    I = unit_summary(REV3, "I3-s200", "I3-dirvis", "I", "rev3_I3-s200.{b}.adv.log")
    if C:
        NUM["third"] = C
    if I:
        NUM["internvl"] = I
    units = [u for u in (C, I) if u]
    if not units:
        return
    order = ["nf4both", "nf4vis", "nf4lm", "rtn8", "rtn5", "noise05", "noise095", "rtn4"]
    rows = [["released precision"] + sum([["0", f3(u["own"]), f3(u["own"]), "---"] for u in units], [])]
    for b in order:
        if not any(b in u["rows"] for u in units):
            continue
        lab = next(u["rows"][b]["label"] for u in units if b in u["rows"])
        row = [lab]
        for u in units:
            r = u["rows"].get(b)
            row += ([f3(r["rho"]) if r["rho"] else "0", f3(r["direct"]), f3(r["carried"]), ci(r["g"])]
                    if r else ["---"] * 4)
        rows.append(row)
    names = ["Qwen2.5-VL-3B", "InternVL3-2B"][:len(units)] if C else ["InternVL3-2B"]
    head = ["build"]
    for nm in names:
        head += [f"$\\rho_V$", "direct", "carried", f"gap $G$ ({nm})"]
    table("table10_third",
          "Two Further Vision Encoders\\\\"
          "Targeted objective, task-level readout, 4/255. Qwen2.5-VL-3B-Instruct: 200 "
          "images at $308\\times308$; InternVL3-2B: 200 images at $448\\times448$; each "
          "model is one self-contained unit on one RTX 4080. Direct is the attack run "
          "against the build, carried the released-weight perturbations evaluated on it",
          "tab:third", "l" + "rrrr" * len(units), head, rows, wide=True)


def b3_cell(tag, b, which="adv"):
    return recs(REV3 / f"{tag}--on-{b}-{which}.jsonl")


def letter_hit(r: dict, ids):
    """Success of the letter objective under its own criterion: the chosen letter."""
    return np.array([int(r[i].get("pred") is not None and r[i].get("pred") == r[i].get("target")) for i in ids],
                    dtype=float)


def t_b3():
    """Run-to-run spread of the primary attack, and the attack aimed at a named
    wrong option; one RTX 4080 unit of model B."""
    rows, out = [], {}
    lt = {b: b3_cell("B3-letter", b) for b in ("released", "nf4vis", "nf4both", "nf4lm")}
    if all(lt.values()):
        ids = common(*lt.values())
        for name, fn in (("task level", lambda r: vec(r, ids)), ("chosen option", lambda r: letter_hit(r, ids))):
            s = fn(lt["released"])
            v = {b: fn(lt[b]) for b in ("nf4vis", "nf4both", "nf4lm")}
            rows.append([f"aimed at a wrong option, {name}", str(len(ids)), f3(float(s.mean()))] +
                        [ci(mean_ci(s - v[b])) for b in ("nf4vis", "nf4both", "nf4lm")])
            out["letter_" + name.replace(" ", "_")] = dict(own=float(s.mean()), n=len(ids),
                                                         delta=mean_ci(v["nf4lm"] - v["nf4vis"]),
                                                         **{b: mean_ci(s - v[b]) for b in v},
                                                         **{f"carried_{b}": float(v[b].mean()) for b in v})
        cl = b3_cell("B3-letter", "released", "clean")
        out["letter_clean"] = acc(cl)
        f = Path("results/raw/attack/rev3/B3-letter/attack_log.jsonl")
        if f.exists():
            L = [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
            out["letter_loss"] = (float(np.mean([x["loss_first"] for x in L])), float(np.mean([x["loss_last"] for x in L])))
        dv, dr = b3_cell("B3-letdir", "nf4vis"), b3_cell("B3-letdir", "released")
        if dv:
            ids2 = common(dv, lt["released"], lt["nf4vis"])
            out["letter_direct_vis"] = dict(
                n=len(ids2), direct=float(vec(dv, ids2).mean()), own=float(vec(lt["released"], ids2).mean()),
                carried=float(vec(lt["nf4vis"], ids2).mean()),
                direct_minus_fp=mean_ci(vec(dv, ids2) - vec(lt["released"], ids2)),
                direct_hit=float(letter_hit(dv, ids2).mean()), own_hit=float(letter_hit(lt["released"], ids2).mean()),
                direct_minus_fp_hit=mean_ci(letter_hit(dv, ids2) - letter_hit(lt["released"], ids2)),
                on_released=(float(vec(dr, sorted(dr)).mean()) if dr else None))
    runs = [("B3-z0", "sentence, zero start"), ("B3-r1", "sentence, random start 1"),
            ("B3-r2", "sentence, random start 2"), ("B3-r3", "sentence, random start 3")]
    rc = {t: {b: b3_cell(t, b) for b in ("released", "nf4vis", "nf4lm")} for t, _ in runs}
    rc = {t: c for t, c in rc.items() if all(c.values())}
    if rc:
        ids = common(*[x for c in rc.values() for x in c.values()])
        gv, gl, own, outcome = [], [], [], []
        if rows:
            rows.append("\\midrule")
        for t, label in runs:
            if t not in rc:
                continue
            c = rc[t]
            s = vec(c["released"], ids)
            a, b = mean_ci(s - vec(c["nf4vis"], ids)), mean_ci(s - vec(c["nf4lm"], ids))
            gv.append(a[0]); gl.append(b[0]); own.append(float(s.mean())); outcome.append(s)
            rows.append([label, str(len(ids)), f3(float(s.mean())), ci(a), "---", ci(b)])
            out[f"run_{t}"] = dict(own=float(s.mean()), nf4vis=a, nf4lm=b, n=len(ids))
        if len(gv) > 1:
            agree = [float(np.mean(outcome[i] == outcome[j])) for i in range(len(outcome))
                     for j in range(i + 1, len(outcome))]
            out["runs"] = dict(k=len(gv), n=len(ids), own_mean=float(np.mean(own)), own_sd=float(np.std(own, ddof=1)),
                               gv_mean=float(np.mean(gv)), gv_sd=float(np.std(gv, ddof=1)),
                               gv_range=(float(min(gv)), float(max(gv))),
                               gl_mean=float(np.mean(gl)), gl_sd=float(np.std(gl, ddof=1)),
                               outcome_agreement=(float(min(agree)), float(np.mean(agree)), float(max(agree))))
            rows.append([f"spread over the {len(gv)} runs (SD)", str(len(ids)), f"{np.std(own, ddof=1):.3f}",
                         f"{np.std(gv, ddof=1):.3f}", "---", f"{np.std(gl, ddof=1):.3f}"])
    NUM["b3"] = out
    if rows:
        table("table11_b3",
              "A Rerun Unit for Model B: Run-to-Run Spread and an Attack Aimed at the Scoring Rule\\\\"
              "Model B, 4/255, 200 steps; every attack and evaluation of this table on one RTX 4080. "
              "The first two rows aim the attack at a named wrong option and score it by the "
              "task-level rule and by whether the model gives that option; the next rows "
              "regenerate the primary attack four times on the same 200 images, once from a "
              "zero start and three times from random starts, and the last row is the "
              "standard deviation over those four runs",
              "tab:b3", "lrrrrr",
              ["attack and readout", "$n$", "own", "$G$ (vision only)", "$G$ (both)", "$G$ (language only)"],
              rows)


def n_a3():
    """Where the simulated W8A8 build's gap comes from (model A, RTX 4080 unit)."""
    c = {b: b3_cell("A3-formal", b) for b in ("released", "w8a8", "w8a8vis", "w8a8lm", "w8only")}
    if not c["released"]:
        return
    out = dict(own=float(vec(c["released"], sorted(c["released"])).mean()))
    for b in ("w8a8", "w8a8vis", "w8a8lm", "w8only"):
        if c[b]:
            g = gap(c["released"], c[b])
            out[b] = dict(g=g["g"], carried=g["carried"], d=g["d"], p=g["p"], n=g["n"])
    f = OUT.parent / "rev3" / "rho_w8a8_A.json"
    if f.exists():
        out["rho"] = json.loads(f.read_text())
    formal = main_cell("A", "released", "targeted", 4, "released")
    if formal:
        ids = common(formal, c["released"])
        out["agree_with_formal"] = float(np.mean(vec(formal, ids) == vec(c["released"], ids)))
        out["formal_own_same_ids"] = float(vec(formal, ids).mean())
    NUM["a3"] = out


def t_runtime600():
    """The CPU runtime legs on the 600 formal images of model A, paired with the
    framework's records on the same files."""
    rt = Path("results/raw/runtime600")
    legs = {k: recs(rt / f"{k}.jsonl") for k in ("adv_default", "adv_q8", "clean_default", "clean_q8")}
    fw = main_cell("A", "released", "targeted", 4, "released")
    out = {}
    for k, r in legs.items():
        if not r:
            continue
        ids = sorted(r)
        s = np.array([int(not r[i].get("correct")) for i in ids], dtype=float)
        ms = [r[i].get("vision_encode_ms") for i in ids if r[i].get("vision_encode_ms")]
        out[k] = dict(n=len(ids), success=mean_ci(s),
                      bit_identical=int(sum(bool(r[i].get("bit_identical")) for i in ids)),
                      max_diff=max(float(r[i].get("pixel_max_abs_diff") or 0) for i in ids),
                      vision_ms_median=float(np.median(ms)) if ms else None)
    if legs["adv_default"] and fw:
        ids = common(legs["adv_default"], fw)
        a = np.array([int(not legs["adv_default"][i].get("correct")) for i in ids], dtype=float)
        f = vec(fw, ids)
        n10, n01 = float(((f == 1) & (a == 0)).sum()), float(((f == 0) & (a == 1)).sum())
        out["runtime_vs_framework"] = dict(n=len(ids), framework=float(f.mean()), runtime=float(a.mean()),
                                           diff=mean_ci(f - a), agree=float(np.mean(f == a)),
                                           p=M.mcnemar_exact(n10, n01))
        lm = [main_cell("A", "released", "targeted", 4, b) for b in ("nf4lm", "awq", "gptq")]
        out["framework_lm_builds"] = [float(vec(c, ids).mean()) for c in lm if c]
    if legs["adv_default"] and legs["adv_q8"]:
        ids = common(legs["adv_default"], legs["adv_q8"])
        a = np.array([int(not legs["adv_default"][i].get("correct")) for i in ids], dtype=float)
        b = np.array([int(not legs["adv_q8"][i].get("correct")) for i in ids], dtype=float)
        n10, n01 = float(((a == 1) & (b == 0)).sum()), float(((a == 0) & (b == 1)).sum())
        out["q8_vs_f16"] = dict(n=len(ids), f16=float(a.mean()), q8=float(b.mean()), n10=n10, n01=n01,
                                p=M.mcnemar_exact(n10, n01), diff=mean_ci(a - b))
    NUM["runtime600"] = out
    if not all(legs.values()) or any(len(r) < 600 for r in legs.values()):
        return
    rows = []
    if fw:
        s = vec(fw, sorted(fw))
        rows.append(["perturbed", "framework, released", "---", "$256\\times256$ (64)", "---",
                     ci(mean_ci(s)), "---"])
    spec = [("adv_default", "perturbed", "F16", "runtime defaults"),
            ("adv_q8", "perturbed", "Q8\\_0", "token floor aligned"),
            ("clean_default", "clean", "F16", "runtime defaults"),
            ("clean_q8", "clean", "Q8\\_0", "token floor aligned")]
    for k, kind, vf, pre in spec:
        o = out[k]
        fed = "$256\\times256$ (64)" if (kind == "perturbed" or "aligned" in pre) else "$224\\times224$ (49)"
        rows.append([kind, f"runtime, {vf}", pre, fed, f"{o['bit_identical']} / {o['n']}", ci(o["success"]),
                     f"{o['vision_ms_median']:.0f}" if o["vision_ms_median"] else "---"])
    table("table9_runtime",
          "The CPU Runtime on Clean and Perturbed Images\\\\"
          "Model A, the 600 formal images; perturbed images are the formal run's files "
          "(targeted, 4/255). llama.cpp multimodal CLI, CPU build, the official GGUF "
          "Q4\\_K\\_M language file with the vision tower from the repository's F16 or "
          "Q8\\_0 file. Fed: the size the runtime gives the vision tower and its number "
          "of visual tokens; bit-identical: images whose 8-bit pixels at the vision "
          "tower equal the framework's. Success is the task-level error rate with a 95\\% "
          "bootstrap interval (one minus accuracy on clean images). Vision is the median "
          "encoding time of one image in ms, single runs on a shared machine",
          "tab:runtime", "lllcccr",
          ["images", "build", "preprocessing", "fed (tokens)", "bit-identical", "success", "vision (ms)"], rows)


# --------------------------------------------------------------- in-text numbers
def n_budget():
    out = {}
    for eps in (2, 4, 8):
        src = main_cell("A", "released", "targeted", eps, "released")
        if not src:
            continue
        row = dict(own=float(vec(src, sorted(src)).mean()))
        for b in ("nf4vis", "nf4both", "nf4lm", "awq", "gptq", "w8a8"):
            t = main_cell("A", "released", "targeted", eps, b)
            if t:
                g = gap(src, t)
                row[b] = dict(g=g["g"], carried=g["carried"], p=g["p"])
        out[str(eps)] = row
    NUM["budget_A"] = out


def n_mattack():
    out = {}
    for model in ("A", "B"):
        src = recs(MAIN / f"{model}-mattack-b16+b32-eps16-s0--on-released-adv.jsonl")
        if not src:
            continue
        row = dict(own=float(vec(src, sorted(src)).mean()))
        for b in ("nf4both", "nf4vis", "nf4lm", "awq", "gptq", "w8a8"):
            t = recs(MAIN / f"{model}-mattack-b16+b32-eps16-s0--on-{b}-adv.jsonl")
            if t:
                g = gap(src, t)
                row[b] = dict(g=g["g"], carried=g["carried"])
        cl = recs(MAIN / f"{model}-mattack-b16+b32-eps16-s0--on-released-clean.jsonl")
        row["clean_error"] = (1 - acc(cl)) if cl else None
        out[model] = row
    NUM["mattack"] = out


def n_extra():
    # model B: NF4 against noise of the same rho_V on the same support
    src = main_cell("B", "released", "targeted", 4, "released")
    nf = main_cell("B", "released", "targeted", 4, "nf4vis")
    for name in ("linnoise095", "linrtn4"):
        no = recs(REV2 / f"B-released-targeted-eps4-s0--on-{name}-adv.jsonl")
        if src and nf and no:
            ids = common(src, nf, no)
            NUM[f"B_nf4vis_minus_{name}"] = mean_ci(vec(no, ids) - vec(nf, ids))
    # the first ladder, which also dosed the position table
    old = {}
    for name in ("noise01", "noise036", "noise07", "noise15", "rtn8", "rtn6", "rtn5", "rtn4"):
        t = recs(Path("results/raw/eval/dose") / f"B-released-targeted-eps4-s0--on-{name}-adv.jsonl")
        if src and t:
            old[name] = gap(src, t)["g"]
    NUM["dose_B_all2d"] = old
    # activation-quantized build and the gradient-free arm
    a_src = main_cell("A", "released", "targeted", 4, "released")
    sq = {b: recs(MAIN / f"A-{b}-square-eps4-s0--on-{b}-adv.jsonl") for b in ("released", "w8a8")}
    NUM["square_A"] = {b: float(vec(r, sorted(r)).mean()) for b, r in sq.items() if r}
    # 448 x 448 unit
    s448 = recs(REV2 / "B448-s200--on-released-adv.jsonl")
    if s448:
        row = dict(own=float(vec(s448, sorted(s448)).mean()), n=len(s448),
                   own_contains=float(vec(s448, sorted(s448), "target_hit").mean()),
                   clean=acc(recs(REV2 / "B448-s200--on-released-clean.jsonl")))
        t = {b: recs(REV2 / f"B448-s200--on-{b}-adv.jsonl") for b in ("nf4vis", "nf4both", "nf4lm")}
        if all(t.values()):
            ids = common(s448, *t.values())
            s = vec(s448, ids)
            for b in t:
                row[b] = mean_ci(s - vec(t[b], ids))
                row[f"clean_{b}"] = acc(recs(REV2 / f"B448-s200--on-{b}-clean.jsonl"))
            row["delta"] = mean_ci(vec(t["nf4lm"], ids) - vec(t["nf4vis"], ids))
        NUM["res448_B"] = row
    # the on-device runtime, paired
    rt = Path("results/raw/runtime")
    f16, q8 = recs(rt / "adv_aligned.jsonl"), recs(rt / "adv_q8_aligned.jsonl")
    if f16 and q8:
        ids = common(f16, q8)
        a, b = vec(f16, ids), vec(q8, ids)
        n10, n01 = float(((a == 1) & (b == 0)).sum()), float(((a == 0) & (b == 1)).sum())
        NUM["runtime_q8"] = dict(n=len(ids), f16=float(a.mean()), q8=float(b.mean()), n10=n10, n01=n01,
                                 p=M.mcnemar_exact(n10, n01), diff=mean_ci(a - b))


def n_strength_pairs():
    """Each ladder arm against the unit's reference on the images they share, and
    the unit's reference against the formal run made on another card."""
    ref = {b: a100_cell("B2-s200", b) for b in ("released", "nf4vis", "nf4both", "nf4lm")}
    if not all(ref.values()):
        return
    out = {}
    for tag in ("B2-s50", "B2-s800", "B2-rand1", "B2-eps16"):
        c = {b: a100_cell(tag, b) for b in ref}
        if not all(c.values()):
            continue
        ids = common(*ref.values(), *c.values())
        row = dict(n=len(ids), own_diff=mean_ci(vec(c["released"], ids) - vec(ref["released"], ids)),
                   ref_own=float(vec(ref["released"], ids).mean()),
                   arm_own=float(vec(c["released"], ids).mean()),
                   ref_contains=float(vec(ref["released"], ids, "target_hit").mean()),
                   arm_contains=float(vec(c["released"], ids, "target_hit").mean()))
        logs = {}
        for t in ("B2-s200", tag):
            f = A100.parent / "rev2_a100_logs" / f"{t}.attack_log.jsonl"
            if f.exists():
                L = {json.loads(l)["item_id"]: json.loads(l)["loss_last"]
                     for l in f.read_text(encoding="utf-8").splitlines() if l.strip()}
                logs[t] = float(np.mean([L[i] for i in ids if i in L]))
        row["ref_loss"], row["arm_loss"] = logs.get("B2-s200"), logs.get(tag)
        for b in ("nf4vis", "nf4both", "nf4lm"):
            g_c = vec(c["released"], ids) - vec(c[b], ids)
            g_r = vec(ref["released"], ids) - vec(ref[b], ids)
            row[b] = dict(arm=mean_ci(g_c), ref=mean_ci(g_r), diff=mean_ci(g_c - g_r))
        out[tag] = row
    NUM["strength_pairs"] = out
    formal = {b: main_cell("B", "released", "targeted", 4, b) for b in ref}
    if all(formal.values()):
        ids = common(*ref.values(), *formal.values())
        row = dict(n=len(ids), own_formal=float(vec(formal["released"], ids).mean()),
                   own_unit=float(vec(ref["released"], ids).mean()),
                   label_agree=float(np.mean(vec(formal["released"], ids) == vec(ref["released"], ids))))
        for b in ("nf4vis", "nf4both", "nf4lm"):
            g_f = vec(formal["released"], ids) - vec(formal[b], ids)
            g_u = vec(ref["released"], ids) - vec(ref[b], ids)
            row[b] = dict(formal=mean_ci(g_f), unit=mean_ci(g_u), diff=mean_ci(g_f - g_u))
        NUM["repro_B"] = row
    cl = {b: acc(a100_cell("B2-s200", b, "clean")) for b in ref}
    NUM["unit_B_clean"] = cl


INTRO_MODELS = [("A", "Qwen3-VL-4B", "#0072B2"), ("B", "Qwen3-VL-2B", "#E69F00"),
                ("C", "Qwen2.5-VL-3B", "#009E73"), ("I", "InternVL3-2B", "#CC79A7")]
INTRO_BUILDS = [("nf4vis", "NF4, vision only", "o"), ("nf4both", "NF4, vision and language", "D"),
                ("nf4lm", "NF4, language only", "s"), ("awq", "AWQ", "v"), ("gptq", "GPTQ", "^"),
                ("w8a8", "simulated W8A8", "P"), ("gguf", "GGUF on the CPU runtime", "*")]


def intro_points():
    """Every deployment build of the four models as (model, build, rho_V, gap triple).
    rho_V is the change to the vision linear weights: NF4's own on each encoder,
    the weight rounding of simulated W8A8, and zero for builds whose image pathway
    is the released one (AWQ, GPTQ, NF4 language-only; the GGUF vision file equals
    the release to rho_V < 1e-4, Table I)."""
    pts = []
    for m in ("A", "B"):
        rv = NUM.get(f"rho_{m}", {}).get("rho_changed_only")
        for b in ("nf4vis", "nf4both", "nf4lm", "awq", "gptq", "w8a8"):
            k = NUM.get(f"paired_{m}_{b}")
            if not k:
                continue
            if b in ("nf4vis", "nf4both"):
                r = rv
            elif b == "w8a8":
                r = NUM.get("a3", {}).get("rho", {}).get("vision", {}).get("rho")
            else:
                r = 0.0
            if r is not None:
                pts.append((m, b, r, k["g"]))
    for m, key in (("C", "third"), ("I", "internvl")):
        rows = NUM.get(key, {}).get("rows", {})
        for b in ("nf4vis", "nf4both", "nf4lm"):
            if b in rows:
                pts.append((m, b, rows[b]["rho"], rows[b]["g"]))
    rt = NUM.get("runtime600", {}).get("runtime_vs_framework")
    if rt:
        pts.append(("A", "gguf", 0.0, rt["diff"]))
    return pts


def fig_intro():
    """Introduction data figure (paper-master-prompt figures_svg.md 2E, analysis paper):
    the gap of every deployment build we measured against how much the build changes
    the image pathway."""
    pts = intro_points()
    if not pts:
        return
    NUM["intro_points"] = [dict(model=m, build=b, rho=r, g=g) for m, b, r, g in pts]
    plt = MO.setup_mpl()
    fig, ax = plt.subplots(figsize=(3.5, 2.7))
    col = {m: c for m, _, c in INTRO_MODELS}
    mk = {b: s for b, _, s in INTRO_BUILDS}
    # small horizontal offsets inside each rho_V cluster so that intervals do not overlap
    off_m = {"A": -0.0045, "B": -0.0015, "C": 0.0015, "I": 0.0045}
    off_b = {"nf4vis": -0.0012, "nf4both": 0.0012, "nf4lm": 0.0, "awq": -0.0008, "gptq": 0.0008,
             "w8a8": 0.0, "gguf": 0.0}
    for m, b, r, (p, lo, hi) in pts:
        # spread only the two crowded clusters (rho_V = 0 and the NF4 cluster near 0.095);
        # the single W8A8 point stays at its measured rho_V
        x = r if b == "w8a8" else r + off_m[m] + off_b[b]
        ax.errorbar(x, p, yerr=[[p - lo], [hi - p]], fmt=mk[b], color=col[m], capsize=1.6, lw=0.8,
                    markersize=6.5 if b == "gguf" else 4.4, markeredgecolor="white", markeredgewidth=0.5,
                    zorder=3)
    ax.axhline(0, color="#4D4D4D", lw=0.6, ls="--", zorder=1)
    ax.set_xlim(-0.012, 0.108)
    ax.set_ylim(-0.14, 0.50)
    ax.set_xticks([0, 0.02, 0.04, 0.06, 0.08, 0.10])
    ax.set_xlabel("change to the vision linear weights, $\\rho_V$")
    ax.set_ylabel("transfer gap $G$")
    ax.grid(axis="x", visible=False)
    from matplotlib.lines import Line2D
    h_m = [Line2D([], [], marker="o", ls="", color=c, markersize=4.4, markeredgecolor="white",
                  markeredgewidth=0.5, label=lab) for _, lab, c in INTRO_MODELS]
    h_b = [Line2D([], [], marker=s, ls="", color="#4D4D4D", markersize=6.0 if b == "gguf" else 4.2,
                  markeredgecolor="white", markeredgewidth=0.5, label=lab) for b, lab, s in INTRO_BUILDS]
    l1 = ax.legend(handles=h_m, loc="upper left", fontsize=6.5, handletextpad=0.2, borderaxespad=0.3,
                   labelspacing=0.25)
    ax.add_artist(l1)
    ax.legend(handles=h_b, loc="upper left", bbox_to_anchor=(0.30, 1.0), fontsize=6.5, handletextpad=0.2,
              borderaxespad=0.3, labelspacing=0.25)
    fig.tight_layout()
    save_fig(fig, "fig_intro", "Transfer gap of every deployment build against its change to the image pathway")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for fn in (t_paired, t_readouts, t_controls, t_dose, t_lmdose, n_native, t_strength,
               fig_strength, t_adaptive, fig_gaps, fig_matrix, t_encoders, n_budget, n_mattack, n_extra,
               n_strength_pairs, t_b3, n_a3, t_runtime600):
        try:
            fn()
        except Exception as e:      # a missing unit must not hide the others
            import traceback
            print(f"!! {fn.__name__}: {type(e).__name__}: {e}")
            traceback.print_exc(limit=2)
    for tag in ("A", "B", "C", "I"):
        s = nf4_rho(tag)
        if s:
            NUM[f"rho_{tag}"] = {k: s[k] for k in ("vision_linear_weights", "changed_by_nf4", "unchanged",
                                                    "rho_all_linear", "rho_changed_only",
                                                    "per_layer_rel_err", "rho_rtn4_all_linear", "by_kind")}
    try:
        fig_intro()           # needs rho_* above and the units computed in the loop
    except Exception as e:
        print(f"!! fig_intro: {type(e).__name__}: {e}")
    if (OUT / "parity.json").exists():
        NUM["parity"] = json.loads((OUT / "parity.json").read_text())
    (OUT / "rev2_numbers.json").write_text(json.dumps(NUM, indent=1, default=float), encoding="utf-8")
    print("numbers ->", OUT / "rev2_numbers.json")


if __name__ == "__main__":
    main()
