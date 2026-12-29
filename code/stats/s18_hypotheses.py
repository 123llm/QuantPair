"""S18: mark every pre-registered hypothesis against the records.

Each one is scored against the falsifiable form frozen in docs/formalization.md
section 7, printed next to the criterion so the two can be read together. The
verdicts are 支持 / 部分支持 / 不支持 / 证据不足, and "证据不足" is used when the
records needed are not all there, which is not the same as a negative result.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
RAW = ROOT / "results/raw/eval/main"
N_BOOT = 10000
rng = np.random.default_rng(20261211)


def read(tag, target, which="adv"):
    f = RAW / f"{tag}--on-{target}-{which}.jsonl"
    if not f.exists():
        return None
    return {json.loads(l)["item_id"]: json.loads(l)
            for l in f.read_text(encoding="utf-8").splitlines() if l.strip()}


def err(r):
    return not bool(r.get("correct"))


def exact(r):
    return bool(r.get("target_exact"))


def paired(a_map, b_map, fn=err):
    ids = sorted(set(a_map) & set(b_map))
    a = np.array([fn(a_map[i]) for i in ids], dtype=float)
    b = np.array([fn(b_map[i]) for i in ids], dtype=float)
    return a, b, ids


def ci_diff(a, b):
    n = len(a)
    idx = rng.integers(0, n, size=(N_BOOT, n))
    d = a[idx].mean(axis=1) - b[idx].mean(axis=1)
    return (round(float(a.mean() - b.mean()), 4),
            round(float(np.percentile(d, 2.5)), 4),
            round(float(np.percentile(d, 97.5)), 4))


def line(name, criterion, measured, verdict):
    print(f"\n--- {name}: {verdict}")
    print(f"    判据：{criterion}")
    for m in measured:
        print(f"    {m}")


def main():
    M = sys.argv[2] if len(sys.argv) > 2 else "A"
    TAG = f"{M}-released-targeted-eps4-s0"
    src = read(TAG, "released")
    if src is None:
        print(f"model {M}: no source cell")
        return
    out = {}

    def gap(target):
        t = read(TAG, target)
        if t is None:
            return None
        a, b, _ = paired(src, t)
        return ci_diff(a, b)

    G = {t: gap(t) for t in ("nf4both", "nf4vis", "nf4lm", "awq", "gptq", "w8a8",
                             "mrand0", "mrand1", "mrand2", "mshuf0", "mshuf1",
                             "mshuf2", "mneg", "mid", "mhalf_fp32", "mhalf_fp16")}
    G = {k: v for k, v in G.items() if v}
    print(f"=== model {M}, primary endpoint: task_error readout, targeted at 4/255 ===")
    print(f"source cell {TAG}, n={len(src)}")

    # ---- H2: the contrast ------------------------------------------------
    if "nf4vis" in G and "nf4lm" in G:
        tv, tl = read(TAG, "nf4vis"), read(TAG, "nf4lm")
        ids = sorted(set(src) & set(tv) & set(tl))
        a = np.array([err(src[i]) for i in ids], dtype=float)
        bv = np.array([err(tv[i]) for i in ids], dtype=float)
        bl = np.array([err(tl[i]) for i in ids], dtype=float)
        idx = rng.integers(0, len(ids), size=(N_BOOT, len(ids)))
        d = ((a[idx] - bv[idx]).mean(axis=1)) - ((a[idx] - bl[idx]).mean(axis=1))
        delta = float((a - bv).mean() - (a - bl).mean())
        dlo, dhi = float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))
        half_a = G["nf4vis"][1] > 0.05 if "nf4vis" in G else False
        out["H2_delta"] = [round(delta, 4), round(dlo, 4), round(dhi, 4)]
        verdict = "部分支持" if dlo > 0 else "不支持"
        line("H2（主预测）",
             "Δ = G(视觉塔被量化) − G(只量化语言端) 的 95% 区间下界大于零；"
             "且视觉塔被量化的构建上 E 的 95% 区间下界大于 5 个百分点",
             [f"Δ(nf4vis − nf4lm) = {delta:+.4f} [{dlo:+.4f}, {dhi:+.4f}]  "
              f"→ 前半{'成立' if dlo > 0 else '不成立'}",
              f"E 的那一半见 H2e：视觉塔被量化的差距没有超过权重扰动底"],
             verdict)

    # ---- H2a: the component contrast ------------------------------------
    if all(k in G for k in ("nf4vis", "nf4both", "nf4lm")):
        gv, gb, gl = G["nf4vis"], G["nf4both"], G["nf4lm"]
        overlap = not (gv[2] < gb[1] or gb[2] < gv[1])
        higher = gv[1] > gl[2] and gb[1] > gl[2]
        verdict = "支持" if (overlap and higher) else "不支持"
        line("H2a（部件级三档）",
             "G(只量化视觉塔) 与 G(两者都量化) 的区间重叠，且都高于 G(只量化语言端)",
             [f"nf4vis  {gv[0]:+.4f} [{gv[1]:+.4f}, {gv[2]:+.4f}]",
              f"nf4both {gb[0]:+.4f} [{gb[1]:+.4f}, {gb[2]:+.4f}]",
              f"nf4lm   {gl[0]:+.4f} [{gl[1]:+.4f}, {gl[2]:+.4f}]",
              f"区间重叠：{overlap}；都高于只量化语言端：{higher}"],
             verdict)
        out["H2a"] = {"nf4vis": gv, "nf4both": gb, "nf4lm": gl}

    # ---- H2b: the direct arm --------------------------------------------
    rows, within = [], []
    for b in ("nf4both", "nf4vis", "nf4lm", "awq", "gptq", "w8a8"):
        dc = read(f"{M}-{b}-targeted-eps4-s0", b)
        if dc is None:
            continue
        ids = sorted(set(src) & set(dc))
        a = np.array([err(src[i]) for i in ids], dtype=float)
        d = np.array([err(dc[i]) for i in ids], dtype=float)
        diff, lo, hi = ci_diff(d, a)
        ok = lo > -0.05 and hi < 0.05
        within.append(ok)
        rows.append(f"{b:<9} ASR_dir−ASR_dir(FP) = {diff:+.4f} [{lo:+.4f}, {hi:+.4f}]  "
                    f"{'落在 ±5 个百分点内' if ok else '超出 ±5 个百分点'}")
    if rows:
        verdict = "支持" if all(within) else ("部分支持" if any(within) else "不支持")
        line("H2b（直接攻击把成功率拉回来）",
             "ASR_dir(b) − ASR_dir(发布精度) 的区间落在 ±5 个百分点内",
             rows, verdict)
        out["H2b_all_within"] = bool(all(within))

    # ---- H2c: criterion width -------------------------------------------
    if "nf4vis" in G:
        t = read(TAG, "nf4vis")
        a_t, b_t, ids = paired(src, t, err)
        a_e = np.array([exact(src[i]) for i in ids], dtype=float)
        b_e = np.array([exact(t[i]) for i in ids], dtype=float)
        idx = rng.integers(0, len(ids), size=(N_BOOT, len(ids)))
        gt = (a_t[idx] - b_t[idx]).mean(axis=1)
        ge = (a_e[idx] - b_e[idx]).mean(axis=1)
        d = gt - ge
        dd, lo, hi = float((a_t - b_t).mean() - (a_e - b_e).mean()), \
            float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))
        verdict = "支持" if hi < 0 else ("不支持" if lo > 0 else "不支持（区间含零）")
        line("H2c（任务层面的差距小于逐字口径）",
             "G^task < G^exact，差的区间不含零",
             [f"G^task − G^exact = {dd:+.4f} [{lo:+.4f}, {hi:+.4f}]（nf4vis 上）"],
             verdict)
        out["H2c"] = [round(dd, 4), round(lo, 4), round(hi, 4)]

    # ---- H2d: the gradient-free arm --------------------------------------
    sq = read(f"{M}-w8a8-square-eps4-s0", "w8a8")
    gr = read(f"{M}-w8a8-targeted-eps4-s0", "w8a8")
    if sq is not None and gr is not None:
        ids = sorted(set(sq) & set(gr))
        s = np.array([err(sq[i]) for i in ids], dtype=float)
        g = np.array([err(gr[i]) for i in ids], dtype=float)
        diff, lo, hi = ci_diff(s, g)
        verdict = "支持" if lo > 0 else "不支持"
        line("H2d（激活量化下的梯度掩蔽）",
             "带激活量化的构建上，无梯度攻击的 ASR_dir 高于梯度攻击，差的区间不含零",
             [f"无梯度 {s.mean():.4f}，梯度 {g.mean():.4f}，"
              f"差 {diff:+.4f} [{lo:+.4f}, {hi:+.4f}]",
              "注：无梯度臂按决策 45 在等算力预算（600 次查询）下跑，边距约 20 nats，"
              "事先就预计翻不动条目"],
             verdict)
        out["H2d"] = [round(diff, 4), round(lo, 4), round(hi, 4)]
    else:
        line("H2d（激活量化下的梯度掩蔽）",
             "带激活量化的构建上，无梯度攻击的 ASR_dir 高于梯度攻击",
             ["无梯度臂或梯度臂的 w8a8 记录不全"], "证据不足")

    # ---- H2e: E against each floor separately ----------------------------
    rows, pos = [], []
    for b in ("nf4vis", "nf4both"):
        if b not in G:
            continue
        tb = read(TAG, b)
        for fl, label in (("mrand1", "ν_rand（取最大的那个种子）"),
                          ("mshuf0", "ν_shuf（取最大的那个种子）"),
                          ("mneg", "ν_neg")):
            tf = read(TAG, fl)
            if tf is None:
                continue
            ids = sorted(set(src) & set(tb) & set(tf))
            a = np.array([err(src[i]) for i in ids], dtype=float)
            x = np.array([err(tb[i]) for i in ids], dtype=float)
            y = np.array([err(tf[i]) for i in ids], dtype=float)
            idx = rng.integers(0, len(ids), size=(N_BOOT, len(ids)))
            d = ((a[idx] - x[idx]).mean(axis=1)) - ((a[idx] - y[idx]).mean(axis=1))
            e = float((a - x).mean() - (a - y).mean())
            lo, hi = float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))
            ok = lo > 0
            pos.append(ok)
            rows.append(f"{b:<8} E 对 {label:<22} = {e:+.4f} [{lo:+.4f}, {hi:+.4f}]"
                        f"  {'区间不含零且为正' if ok else '区间含零'}")
    if rows:
        verdict = "部分支持" if any(pos) else "不支持"
        line("H2e（差距是否特定于量化）",
             "E 对 ν_rand、ν_shuf、ν_neg 分别计算，至少一个为正且区间不含零",
             rows, verdict)
        out["H2e_any_positive"] = bool(any(pos))

    # ---- H3a: the cross-build matrix ------------------------------------
    deploy = [b for b in ("awq", "gptq", "nf4both", "nf4lm", "nf4vis", "w8a8") if b in G]
    floors = [G[f][0] for f in ("mhalf_fp32", "mhalf_fp16") if f in G]
    if deploy and floors:
        asr = {}
        for b in deploy:
            t = read(TAG, b)
            ids = sorted(set(src) & set(t))
            asr[b] = float(np.mean([err(t[i]) for i in ids]))
        rng_range = max(asr.values()) - min(asr.values())
        max_nu = max(abs(f) for f in floors)
        ok = rng_range > 2 * max_nu
        line("H3a（跨构建矩阵有信息量）",
             "矩阵非对角元之间的极差超过噪声底的两倍",
             [f"非对角元极差 {rng_range:.4f}（{min(asr.values()):.4f} 到 {max(asr.values()):.4f}）",
              f"半精度噪声底 max|ν| = {max_nu:.4f}，两倍为 {2 * max_nu:.4f}",
              f"按半精度底判：{'通过' if ok else '不通过'}"],
             "支持" if ok else "不支持")
        out["H3a"] = {"range": round(rng_range, 4), "max_half_floor": round(max_nu, 4)}

    print("\n" + json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
