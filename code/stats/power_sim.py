"""Power simulation for the paired cross-precision measurement, run before any data.

Two questions, both answered on synthetic paired binary outcomes:

(1) With n images, can we show that the gap exceeds the noise floor, i.e. that
    E = G - max{nu_half, nu_hw, nu_rand, nu_shuf} is above a threshold?
    The max over four *estimated* noise floors is biased upward, which costs
    power; the simulation quantifies that cost.

(2) With n images, does the equivalence test for H2a have power, i.e. if the
    direct white-box success rates on the released-precision model and on the
    quantized build are truly equal, how often does the two-one-sided-test
    conclude equivalence within the margin?

Nothing here is a result of the paper. The output only informs the choice of
n and of the equivalence margin, recorded in docs/feasibility.md.

Model
-----
Statistical unit is the image; each image carries `k` questions whose outcomes
share an image-level random effect (clustering). For a pair of model versions
with marginal success rates p1 >= p2, the joint law per question is set by the
reverse-discordance probability d = P(s1=0, s2=1); then P(s1=1, s2=0) = d + (p1-p2).
Confidence intervals come from the image-level bootstrap actually planned for
the paper, so the simulated power includes the bootstrap's own noise.
"""
import argparse
import itertools
import json

import numpy as np


def paired_draw(rng, n, k, p1, gap, d, rho):
    """Return (s1, s2) arrays of shape (n, k) with marginals p1, p1-gap.

    rho controls how much of the per-question variation is shared within an
    image: a per-image uniform shift of the latent threshold.
    """
    p2 = p1 - gap
    p11 = p1 - (d + gap)          # both succeed
    p10 = d + gap                 # only version 1
    p01 = d                       # only version 2
    p00 = 1.0 - p11 - p10 - p01
    if min(p11, p10, p01, p00) < 0:
        return None
    probs = np.array([p11, p10, p01, p00])
    # image-level effect: tilt the categorical weights per image
    tilt = rng.normal(0.0, rho, size=(n, 1))
    w = np.clip(probs[None, None, :] * np.exp(np.stack([tilt, tilt, -tilt, -tilt], axis=-1)), 1e-9, None)
    w = w / w.sum(axis=-1, keepdims=True)
    w = np.broadcast_to(w, (n, k, 4))
    u = rng.random((n, k, 1))
    cat = (u > np.cumsum(w, axis=-1)).sum(axis=-1)      # 0..3
    s1 = np.isin(cat, [0, 1]).astype(float)
    s2 = np.isin(cat, [0, 2]).astype(float)
    return s1, s2


def boot_ci(rng, stat_per_image, n_boot, alpha=0.05):
    """Image-level bootstrap CI of the mean of a per-image statistic."""
    n = stat_per_image.shape[0]
    idx = rng.integers(0, n, size=(n_boot, n))
    means = stat_per_image[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def one_trial_gap(rng, n, k, p_fp, g_true, nu_true, d, rho, n_boot, thresh, n_floors):
    """E = G - max(estimated noise floors); return CI lower bound of E."""
    out = paired_draw(rng, n, k, p_fp, g_true, d, rho)
    if out is None:
        return None
    s_fp, s_b = out
    g_img = (s_fp - s_b).mean(axis=1)                   # per-image gap
    floors_img = []
    for _ in range(n_floors):
        o = paired_draw(rng, n, k, p_fp, nu_true, d, rho)
        if o is None:
            return None
        a, c = o
        floors_img.append((a - c).mean(axis=1))
    # bootstrap E jointly: same resampled images for gap and every floor
    idx = rng.integers(0, n, size=(n_boot, n))
    g_boot = g_img[idx].mean(axis=1)
    f_boot = np.stack([f[idx].mean(axis=1) for f in floors_img], axis=0).max(axis=0)
    e_boot = g_boot - f_boot
    lo = float(np.quantile(e_boot, 0.025))
    return lo, float(g_img.mean()), float(np.max([f.mean() for f in floors_img]))


def one_trial_equiv(rng, n, k, p_dir, d, rho, n_boot, margin, true_diff):
    """TOST for ASR_dir(b) - ASR_dir(FP) within +-margin, using the bootstrap CI."""
    out = paired_draw(rng, n, k, p_dir, true_diff, d, rho)
    if out is None:
        return None
    a, b = out
    diff_img = (a - b).mean(axis=1)
    lo, hi = boot_ci(rng, diff_img, n_boot, alpha=0.10)   # 90% CI for TOST at 5%
    return bool(lo > -margin and hi < margin)


def run(a):
    rng = np.random.default_rng(a.seed)
    rows = []
    for n, g_true, nu_true in itertools.product(a.n_images, a.gaps, a.floors):
        res = [one_trial_gap(rng, n, a.k, a.p_fp, g_true, nu_true, a.d, a.rho,
                             a.n_boot, a.thresh, a.n_floors) for _ in range(a.trials)]
        res = [r for r in res if r is not None]
        if not res:
            rows.append(dict(kind="gap", n=n, g_true=g_true, nu_true=nu_true, power=None,
                             note="infeasible joint law"))
            continue
        los = np.array([r[0] for r in res])
        rows.append(dict(kind="gap", n=n, g_true=g_true, nu_true=nu_true,
                         power_above_0=round(float(np.mean(los > 0)), 3),
                         power_above_thresh=round(float(np.mean(los > a.thresh)), 3),
                         mean_g_hat=round(float(np.mean([r[1] for r in res])), 3),
                         mean_maxfloor_hat=round(float(np.mean([r[2] for r in res])), 3),
                         trials=len(res)))
    for n, true_diff in itertools.product(a.n_images, a.equiv_true_diffs):
        res = [one_trial_equiv(rng, n, a.k, a.p_dir, a.d, a.rho, a.n_boot, a.margin, true_diff)
               for _ in range(a.trials)]
        res = [r for r in res if r is not None]
        rows.append(dict(kind="equiv", n=n, true_diff=true_diff, margin=a.margin,
                         rate_concluded_equivalent=round(float(np.mean(res)), 3) if res else None,
                         trials=len(res)))
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=600)
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--n_images", type=int, nargs="+", default=[200, 300, 500, 800])
    ap.add_argument("--gaps", type=float, nargs="+", default=[0.10, 0.20, 0.30, 0.48])
    ap.add_argument("--floors", type=float, nargs="+", default=[0.02, 0.05, 0.10])
    ap.add_argument("--equiv_true_diffs", type=float, nargs="+", default=[0.0, 0.02])
    ap.add_argument("--k", type=int, default=1, help="questions per image")
    ap.add_argument("--p_fp", type=float, default=0.70, help="transfer ASR on the released-precision model")
    ap.add_argument("--p_dir", type=float, default=0.85, help="direct white-box ASR")
    ap.add_argument("--d", type=float, default=0.05, help="reverse-discordance probability")
    ap.add_argument("--rho", type=float, default=0.3, help="image-level clustering strength")
    ap.add_argument("--margin", type=float, default=0.05)
    ap.add_argument("--thresh", type=float, default=0.05)
    ap.add_argument("--n_floors", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20261207)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    rows = run(a)
    for r in rows:
        print(json.dumps(r, ensure_ascii=False))
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            json.dump(dict(args=vars(a), rows=rows), fh, indent=1, ensure_ascii=False)
