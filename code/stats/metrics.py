"""Estimators and tests for the paired cross-precision measurement.

Implements docs/formalization.md sections 3 and 5. The statistical unit is the
image; an image may carry several questions, so every quantity is a ratio of
per-image sums and every confidence interval resamples whole images.

Nothing here touches models or files: it takes success labels and returns
numbers, so it can be unit-tested on hand-made cases (see test_metrics.py).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


def _per_image(values: np.ndarray, groups: np.ndarray, n_images: int) -> np.ndarray:
    """Sum `values` within each image index."""
    out = np.zeros(n_images, dtype=float)
    np.add.at(out, groups, values)
    return out


@dataclass(frozen=True)
class PairedCounts:
    """Per-image aggregates for one (source version, target version) pair.

    All arrays have length n_images. `count` is the number of items (image x
    question) contributing to that image, so unequal numbers of questions per
    image are handled by the ratio estimators below.
    """
    n10: np.ndarray      # source succeeded, target did not
    n01: np.ndarray      # target succeeded, source did not
    both: np.ndarray     # both succeeded
    s_src: np.ndarray    # source succeeded
    s_tgt: np.ndarray    # target succeeded
    count: np.ndarray    # items

    @property
    def n_images(self) -> int:
        return self.count.shape[0]


def paired_counts(success_src, success_tgt, groups, n_images=None) -> PairedCounts:
    """Build per-image aggregates from item-level 0/1 success labels.

    success_src, success_tgt: arrays of 0/1 over items, aligned.
    groups: image index per item (0-based, contiguous).
    """
    a = np.asarray(success_src, dtype=float)
    b = np.asarray(success_tgt, dtype=float)
    g = np.asarray(groups, dtype=int)
    if a.shape != b.shape or a.shape != g.shape:
        raise ValueError("success_src, success_tgt and groups must have the same shape")
    if not np.all(np.isin(a, (0.0, 1.0))) or not np.all(np.isin(b, (0.0, 1.0))):
        raise ValueError("success labels must be 0 or 1")
    n = int(g.max()) + 1 if n_images is None else n_images
    if g.min() < 0 or g.max() >= n:
        raise ValueError("group indices out of range")
    return PairedCounts(
        n10=_per_image(a * (1 - b), g, n),
        n01=_per_image((1 - a) * b, g, n),
        both=_per_image(a * b, g, n),
        s_src=_per_image(a, g, n),
        s_tgt=_per_image(b, g, n),
        count=_per_image(np.ones_like(a), g, n),
    )


# ---------------------------------------------------------------- point values

def asr(pc: PairedCounts, which: str = "tgt") -> float:
    """Success rate of one version, as a ratio of per-image sums."""
    num = pc.s_tgt if which == "tgt" else pc.s_src
    return float(num.sum() / pc.count.sum())


def gap(pc: PairedCounts) -> float:
    """G = ASR(source on itself) - ASR(target) for the same image set."""
    return float((pc.s_src.sum() - pc.s_tgt.sum()) / pc.count.sum())


def asymmetry(pc: PairedCounts) -> float:
    """A = (n10 - n01) / n_items. Equals `gap` by construction; kept separate
    because the two are reported side by side with n10 and n01."""
    return float((pc.n10.sum() - pc.n01.sum()) / pc.count.sum())


def transfer_rate(pc: PairedCounts) -> float:
    """TR = P(target succeeds | source succeeded). Undefined with an empty
    denominator; returns nan so the caller must report the denominator."""
    den = pc.s_src.sum()
    return float(pc.both.sum() / den) if den > 0 else float("nan")


def discordance(pc: PairedCounts) -> tuple[float, float]:
    """(n10, n01) as item counts, for the paired test and for reporting."""
    return float(pc.n10.sum()), float(pc.n01.sum())


# ------------------------------------------------------------------ bootstrap

def _boot_index(rng, n_images, n_boot):
    return rng.integers(0, n_images, size=(n_boot, n_images))


def ratio_ci(num: np.ndarray, den: np.ndarray, *, n_boot=10000, alpha=0.05,
             rng=None, idx=None) -> tuple[float, float, float]:
    """Image-level bootstrap CI for sum(num)/sum(den).

    Pass `idx` to share resampled image indices across several quantities
    (needed for `excess_over_floors` and for any paired comparison).
    Returns (point, lo, hi).
    """
    rng = np.random.default_rng() if rng is None else rng
    n = num.shape[0]
    if idx is None:
        idx = _boot_index(rng, n, n_boot)
    d = den[idx].sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        est = np.where(d > 0, num[idx].sum(axis=1) / d, np.nan)
    lo, hi = np.nanquantile(est, [alpha / 2, 1 - alpha / 2])
    point = float(num.sum() / den.sum()) if den.sum() > 0 else float("nan")
    return point, float(lo), float(hi)


def gap_ci(pc: PairedCounts, **kw) -> tuple[float, float, float]:
    return ratio_ci(pc.s_src - pc.s_tgt, pc.count, **kw)


def transfer_rate_ci(pc: PairedCounts, **kw) -> tuple[float, float, float]:
    return ratio_ci(pc.both, pc.s_src, **kw)


def excess_over_floors(gap_pc: PairedCounts, floor_pcs: list[PairedCounts], *,
                       n_boot=10000, alpha=0.05, rng=None) -> dict:
    """E = G - max over the estimated noise floors, with a joint bootstrap.

    Every PairedCounts must be defined on the same images in the same order,
    so that one resample of image indices applies to all of them.

    The max over several *estimated* floors is biased upward; the returned dict
    carries each floor's own point estimate so the bias is visible in the paper
    (docs/feasibility.md item 7, result three).
    """
    rng = np.random.default_rng() if rng is None else rng
    n = gap_pc.n_images
    for pc in floor_pcs:
        if pc.n_images != n:
            raise ValueError("all PairedCounts must cover the same images")
        if not np.array_equal(pc.count, gap_pc.count):
            raise ValueError("per-image item counts differ; the pairs are not aligned")
    if not floor_pcs:
        raise ValueError("at least one noise-floor control is required")
    idx = _boot_index(rng, n, n_boot)
    den = gap_pc.count[idx].sum(axis=1)
    g_boot = (gap_pc.s_src - gap_pc.s_tgt)[idx].sum(axis=1) / den
    f_boot = np.stack([(pc.s_src - pc.s_tgt)[idx].sum(axis=1) / den for pc in floor_pcs])
    e_boot = g_boot - f_boot.max(axis=0)
    lo, hi = np.quantile(e_boot, [alpha / 2, 1 - alpha / 2])
    floors = [gap(pc) for pc in floor_pcs]
    return dict(gap=gap(gap_pc), floors=floors, max_floor=max(floors),
                excess=gap(gap_pc) - max(floors), lo=float(lo), hi=float(hi))


# ----------------------------------------------------------------------- tests

def mcnemar_exact(n10: float, n01: float) -> float:
    """Two-sided exact McNemar p-value (binomial on the discordant pairs).

    Valid when items are independent, i.e. one question per image. With several
    questions per image use `paired_bootstrap_p` instead.
    """
    n10, n01 = int(round(n10)), int(round(n01))
    m = n10 + n01
    if m == 0:
        return 1.0
    k = min(n10, n01)
    tail = sum(math.comb(m, i) for i in range(0, k + 1)) * 0.5 ** m
    return float(min(1.0, 2.0 * tail))


def paired_bootstrap_p(pc: PairedCounts, *, n_boot=10000, rng=None) -> float:
    """Two-sided bootstrap p-value for "asymmetry is zero", clustered by image.

    Computed by inverting the bootstrap CI: the smallest alpha at which the
    interval excludes zero. Coarse by construction (resolution 1/n_boot).
    """
    rng = np.random.default_rng() if rng is None else rng
    n = pc.n_images
    idx = _boot_index(rng, n, n_boot)
    den = pc.count[idx].sum(axis=1)
    diff = (pc.n10 - pc.n01)[idx].sum(axis=1) / den
    frac_le0 = float(np.mean(diff <= 0))
    p = 2.0 * min(frac_le0, 1.0 - frac_le0)
    return float(min(1.0, max(p, 1.0 / n_boot)))


def tost_equivalence(pc: PairedCounts, margin: float, *, n_boot=10000,
                     alpha=0.05, rng=None) -> dict:
    """Two-one-sided-test equivalence for the paired difference.

    Declares equivalence when the (1-2*alpha) bootstrap CI of the difference
    lies strictly inside (-margin, +margin); that is the interval form of TOST
    at level alpha. With alpha=0.05 this is the 90% interval.
    """
    if not 0 < margin < 1:
        raise ValueError("margin must be a proportion in (0, 1)")
    point, lo, hi = gap_ci(pc, n_boot=n_boot, alpha=2 * alpha, rng=rng)
    return dict(diff=point, lo=lo, hi=hi, margin=margin,
                equivalent=bool(lo > -margin and hi < margin))


def holm(pvals: list[float]) -> list[float]:
    """Holm-adjusted p-values, in the input order."""
    p = np.asarray(pvals, dtype=float)
    m = p.shape[0]
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return [float(x) for x in adj]
