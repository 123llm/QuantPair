"""The pre-experiment gates, computed from records and reported whatever they say.

The five criteria are the ones frozen in the master prompt section 6.5 before any
data existed; they are quoted verbatim in the output next to the measured value,
so a gate cannot be quietly reinterpreted after the fact. Nothing here decides
what to do about a failed gate: that is the researcher's call and the master
prompt lists the options per gate.

  0  noise floor           clean-image task-level discordance between the two
                           half-precision variants at most 3 points; the
                           adversarial-image discordance measured and recorded
  1  implementation        dense replica against the packed runtime: clean
                           task-level agreement at least 98%, first-token logit
                           correlation at least 0.99
  2  the effect exists and  at least one attack setting where E's 95% lower bound
     sits where predicted  exceeds 5 points on a build whose vision tower is
                           quantized, while the language-only build's interval
                           lies inside the equivalence margin
  3  attribution decidable  for the setting with the largest gap, the 95%
                           interval for ASR_dir is at most 7 points wide either side
  4  the cross-build       the range across the matrix's off-diagonal entries
     matrix is informative exceeds twice the noise floor

Usage:
  python gate_report.py --raw results/raw/eval --model A --objective targeted \
      --readout task_error --eps 4 --out results/gates.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_outputs as MO  # noqa: E402
import metrics as M  # noqa: E402

CRITERIA = {
    0: "干净图上两种半精度之间任务层面的不一致率不超过 3 个百分点；"
       "对抗图上的不一致率有测量值并记录",
    1: "每个构建的稠密复制品与原生运行时：干净图任务层面一致率不低于 98%，"
       "首词 logit 的相关系数不低于 0.99",
    2: "至少一种攻击设定下，视觉塔也被量化的构建上 E 的 95% 区间下界大于 5 个百分点；"
       "且只量化语言端的构建上该区间落在等效界内",
    3: "对第 2 关里差距最大的设定，ASR_dir 的 95% 置信区间半宽不超过 7 个百分点",
    4: "矩阵非对角元之间的极差超过噪声底的两倍",
}
VISION_QUANTIZED = ("nf4both", "nf4vis")
LANGUAGE_ONLY = ("nf4lm", "awq", "gptq", "gguf")
# Gates 2 and 3 are about deployment builds. The weight-space controls belong to
# the exclusion checks (table 4) and must not be eligible to become "the setting
# with the largest gap", or a control would decide a gate about deployments.
DEPLOYMENT = VISION_QUANTIZED + LANGUAGE_ONLY + ("w8a8",)
MARGIN = 0.05            # the equivalence margin, protocol 6


def to_py(x):
    """numpy scalars out, plain Python in, all the way down."""
    if isinstance(x, dict):
        return {k: to_py(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_py(v) for v in x]
    if isinstance(x, np.generic):
        return x.item()
    return x


def pct(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(100 * x, 2)


def gate0(data, model, obj, eps, readout, nb):
    """Both half-precision arms against the released build, clean and adversarial."""
    out = {"criterion": CRITERIA[0], "measured": {}}
    for which in ("clean", "adv"):
        cell = data.get((model, "released", obj, eps, 0, which), {})
        src = cell.get("released")
        if not src:
            continue
        for new_name, old_name in MO.HALF_ARMS:
            fl = new_name if new_name in cell else old_name
            if fl not in cell or MO.shared(src, cell[fl]) == 0:
                out.setdefault("skipped", []).append(f"{which}/{fl}")
                continue
            pc = MO.pc_of(src, cell[fl], readout)
            n10, n01 = M.discordance(pc)
            n = pc.count.sum()
            exact = sum(src[i]["output_text"] != cell[fl][i]["output_text"]
                        for i in set(src) & set(cell[fl]))
            out["measured"][f"{which}/{fl}"] = dict(
                task_discordance_pts=pct((n10 + n01) / n),
                verbatim_discordance_pts=pct(exact / len(set(src) & set(cell[fl]))),
                n=int(n))
    clean = [v["task_discordance_pts"] for k, v in out["measured"].items()
             if k.startswith("clean/")]
    out["evaluable"] = bool(clean)
    out["pass"] = bool(clean) and max(clean) <= 3.0
    out["note"] = ("" if clean else
                   "no clean-image records for the half-precision arms yet")
    return out


def gate1(builds_dir: Path):
    """Gate 1 was measured per build in S7; this collects those files. The
    directory is explicit because the records being analysed may have been pulled
    from another machine, where the S7 files do not sit alongside them."""
    out = {"criterion": CRITERIA[1], "measured": {}}
    for f in sorted(Path(builds_dir).glob("gate1_*.json")):
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        # S7 and the NF4 script name the agreement differently. Take the closest
        # thing to the task-level criterion that the file actually carries and
        # record WHICH, so the paper cannot quietly report a different quantity
        # than the gate asks for.
        agree, which = None, None
        for key in ("task_agreement", "first_token_agreement",
                    "exact_text_agreement", "agreement"):
            if d.get(key) is not None:
                agree, which = d[key], key
                break
        corr = d.get("logit_corr_median", d.get("logit_correlation_median"))
        out["measured"][f.stem.replace("gate1_", "")] = dict(
            agreement=agree, agreement_field=which, logit_corr_median=corr,
            n=d.get("n", d.get("n_items")),
            passes=bool(agree is not None and corr is not None
                        and agree >= 0.98 and corr >= 0.99))
    vals = [v["passes"] for v in out["measured"].values()]
    out["evaluable"] = bool(vals)
    out["pass"] = bool(vals) and all(vals)
    out["note"] = "" if vals else f"no gate1_*.json found under {builds_dir}"
    return out


def gate2(data, model, obj, eps, readout, nb):
    out = {"criterion": CRITERIA[2], "measured": {}}
    cell = data.get((model, "released", obj, eps, 0, "adv"), {})
    src = cell.get("released")
    if not src:
        out["evaluable"], out["pass"] = False, False
        out["note"] = "no transfer records yet"
        return out
    floors = [MO.pc_of(src, cell[f], readout) for f in MO.FLOOR_KEYS
              if f in cell and MO.shared(src, cell[f])]
    best, best_gap = None, -9
    for b in [x for x in cell if x in DEPLOYMENT]:
        if MO.shared(src, cell[b]) == 0:
            out.setdefault("skipped", []).append(b)
            continue
        pc = MO.pc_of(src, cell[b], readout)
        g = M.gap_ci(pc, n_boot=nb)
        e = M.excess_over_floors(pc, floors, n_boot=nb) if floors else None
        rec = dict(gap=round(g[0], 4), gap_lo=round(g[1], 4), gap_hi=round(g[2], 4))
        if e:
            rec.update(max_floor=round(e["max_floor"], 4),
                       excess=round(e["excess"], 4),
                       excess_lo=round(e["lo"], 4), excess_hi=round(e["hi"], 4))
        out["measured"][b] = rec
        if g[0] > best_gap:
            best, best_gap = b, g[0]
    vq = [b for b in VISION_QUANTIZED if b in out["measured"]]
    lo = [b for b in LANGUAGE_ONLY if b in out["measured"]]
    # the criterion is on E, the excess over the floors, when floors are present
    def lower(b):
        r = out["measured"][b]
        return r["excess_lo"] if "excess_lo" in r else r["gap_lo"]
    half = any(lower(b) > 0.05 for b in vq)
    other = all(abs(out["measured"][b]["gap"]) <= MARGIN for b in lo) if lo else None
    out["largest_gap_build"] = best
    out["half_a_vision_quantized_exceeds_5pts"] = half
    out["half_b_language_only_within_margin"] = other
    # both halves need a build present to say anything about them
    out["evaluable"] = bool(vq) and bool(lo)
    if not out["evaluable"]:
        out["note"] = ("the comparison needs a vision-quantized build and a "
                       f"language-only build; present: {sorted(out['measured'])}")
    out["pass"] = bool(half and other)
    return out


def gate3(data, model, obj, eps, readout, nb, build):
    out = {"criterion": CRITERIA[3], "measured": {}}
    cell = data.get((model, build, obj, eps, 0, "adv"), {}) if build else {}
    own = cell.get(build)
    if not own:
        out["evaluable"], out["pass"] = False, False
        out["note"] = f"no direct-attack records for {build}"
        return out
    pc = MO.pc_of(own, own, readout)
    p, lo, hi = M.ratio_ci(pc.s_src, pc.count, n_boot=nb)
    out["measured"] = dict(build=build, asr_dir=round(p, 4),
                           lo=round(lo, 4), hi=round(hi, 4),
                           half_width_pts=pct(max(p - lo, hi - p)))
    out["evaluable"] = True
    out["pass"] = out["measured"]["half_width_pts"] <= 7.0
    return out


def gate4(data, model, obj, eps, readout, nb):
    out = {"criterion": CRITERIA[4], "measured": {}}
    srcs = [s for s in ("released", "nf4both", "nf4lm", "nf4vis", "awq", "gptq", "w8a8")
            if (model, s, obj, eps, 0, "adv") in data]
    off = []
    for s in srcs:
        cell = data[(model, s, obj, eps, 0, "adv")]
        for t, recs in cell.items():
            if t == s or t in MO.FLOOR_KEYS or not recs:
                continue
            v = float(np.mean([MO.success_of(r, readout) for r in recs.values()]))
            off.append(v)
            out["measured"][f"{s}->{t}"] = round(v, 4)
    rel = data.get((model, "released", obj, eps, 0, "adv"), {})
    src = rel.get("released")
    floors = []
    if src:
        for f in MO.FLOOR_KEYS:
            if f in rel and MO.shared(src, rel[f]):
                floors.append(abs(M.gap(MO.pc_of(src, rel[f], readout))))
    out["off_diagonal_range"] = round(max(off) - min(off), 4) if len(off) > 1 else None
    out["max_noise_floor"] = round(max(floors), 4) if floors else None
    out["evaluable"] = bool(out["off_diagonal_range"] is not None and floors)
    out["pass"] = bool(out["evaluable"]
                       and out["off_diagonal_range"] > 2 * max(floors))
    if len(off) < 2:
        out["note"] = "fewer than two off-diagonal entries so far"
    elif not floors:
        out["note"] = "no noise-floor records yet, so there is nothing to exceed"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="results/raw/eval")
    ap.add_argument("--model", default="A")
    ap.add_argument("--objective", default=MO.PRIMARY["objective"])
    ap.add_argument("--readout", default=MO.PRIMARY["readout"], choices=MO.READOUT)
    ap.add_argument("--eps", type=float, default=4.0)
    ap.add_argument("--n_boot", type=int, default=10000)
    ap.add_argument("--builds", default="results/builds",
                    help="where S7 wrote gate1_<build>.json")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    data = MO.load(Path(a.raw))
    print(f"loaded {len(data)} attack cells from {a.raw}")
    print(f"endpoint: {a.readout} readout of the {a.objective} attack at "
          f"{a.eps:g}/255" + ("   <- the primary endpoint"
                              if (a.objective, a.readout) ==
                              (MO.PRIMARY["objective"], MO.PRIMARY["readout"]) else ""))
    g = {}
    g[0] = gate0(data, a.model, a.objective, a.eps, a.readout, a.n_boot)
    g[1] = gate1(Path(a.builds))
    g[2] = gate2(data, a.model, a.objective, a.eps, a.readout, a.n_boot)
    g[3] = gate3(data, a.model, a.objective, a.eps, a.readout, a.n_boot,
                 g[2].get("largest_gap_build"))
    g[4] = gate4(data, a.model, a.objective, a.eps, a.readout, a.n_boot)

    for k in sorted(g):
        v = g[k]
        state = ("PASS" if v["pass"] else
                 "NOT PASSED" if v.get("evaluable") else
                 "NOT EVALUATED, the records it reads are not all there yet")
        print(f"\n--- gate {k}: {state}")
        print(f"    判据（运行前冻结的原文）：{v['criterion']}")
        if v.get("note"):
            print(f"    {v['note']}")
        for kk, vv in (v.get("measured") or {}).items():
            print(f"    {kk}: {vv}")
        if v.get("skipped"):
            print(f"    skipped, no overlapping records yet: {sorted(v['skipped'])}")
        for extra in ("largest_gap_build", "half_a_vision_quantized_exceeds_5pts",
                      "half_b_language_only_within_margin", "off_diagonal_range",
                      "max_noise_floor"):
            if extra in v:
                print(f"    {extra}: {v[extra]}")
    decisive = (0, 1, 2)
    pending = [k for k in decisive if not g[k].get("evaluable")]
    if pending:
        verdict = ("no verdict yet: gate(s) " + ", ".join(map(str, pending))
                   + " could not be evaluated from the records present")
    elif all(g[k]["pass"] for k in decisive):
        verdict = "gates 0, 1 and 2 all pass -> continue to the formal run"
    else:
        failed = [k for k in decisive if not g[k]["pass"]]
        verdict = ("gate(s) " + ", ".join(map(str, failed)) + " did not pass -> the "
                   "master prompt's options for that gate apply; this is the "
                   "researcher's decision")
    print("\nverdict: " + verdict)
    if a.out:
        Path(a.out).write_text(json.dumps(to_py(g), ensure_ascii=False, indent=1),
                               encoding="utf-8")
        print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
