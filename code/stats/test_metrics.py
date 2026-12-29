"""Unit tests for code/stats/metrics.py. Run: python -I code/stats/test_metrics.py

Hand-made cases only; no models, no files.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metrics as M  # noqa: E402

FAIL = []


def check(name, cond, extra=""):
    if cond:
        print(f"  ok   {name}")
    else:
        print(f"  FAIL {name} {extra}")
        FAIL.append(name)


def approx(a, b, tol=1e-9):
    return abs(a - b) <= tol


print("paired_counts and point values")
# 10 items, one question per image. src succeeds on 8, tgt on 5; 4 both, 4 only-src, 1 only-tgt.
src = np.array([1, 1, 1, 1, 1, 1, 1, 1, 0, 0])
tgt = np.array([1, 1, 1, 1, 0, 0, 0, 0, 1, 0])
grp = np.arange(10)
pc = M.paired_counts(src, tgt, grp)
check("asr src", approx(M.asr(pc, "src"), 0.8))
check("asr tgt", approx(M.asr(pc, "tgt"), 0.5))
check("gap", approx(M.gap(pc), 0.3))
check("asymmetry equals gap", approx(M.asymmetry(pc), M.gap(pc)))
n10, n01 = M.discordance(pc)
check("n10 n01", (n10, n01) == (4.0, 1.0), f"got {(n10, n01)}")
check("transfer rate", approx(M.transfer_rate(pc), 4 / 8))

print("clustering: ratio estimator weights by items, not by image")
# image 0 has 3 questions (all src-only successes), image 1 has 1 question (both fail)
src2 = np.array([1, 1, 1, 0])
tgt2 = np.array([0, 0, 0, 0])
grp2 = np.array([0, 0, 0, 1])
pc2 = M.paired_counts(src2, tgt2, grp2)
check("gap over items", approx(M.gap(pc2), 3 / 4))
check("per-image counts", list(pc2.count) == [3.0, 1.0])

print("empty transfer denominator")
pc3 = M.paired_counts(np.array([0, 0]), np.array([0, 1]), np.array([0, 1]))
check("transfer rate is nan", np.isnan(M.transfer_rate(pc3)))

print("bootstrap CI covers the point estimate")
rng = np.random.default_rng(0)
point, lo, hi = M.gap_ci(pc, n_boot=4000, rng=rng)
check("gap point", approx(point, 0.3))
check("gap CI brackets point", lo <= point <= hi, f"[{lo:.3f}, {hi:.3f}]")
check("gap CI inside [-1,1]", -1 <= lo and hi <= 1)

print("excess over floors: zero-floor case reduces to the gap")
zero = M.paired_counts(src, src, grp)  # identical versions -> floor 0
res = M.excess_over_floors(pc, [zero], n_boot=3000, rng=np.random.default_rng(1))
check("floor is zero", approx(res["max_floor"], 0.0))
check("excess equals gap", approx(res["excess"], 0.3))
check("excess CI brackets", res["lo"] <= res["excess"] <= res["hi"])

print("excess over floors: a floor equal to the gap gives excess 0")
same = M.paired_counts(src, tgt, grp)
res2 = M.excess_over_floors(pc, [same], n_boot=3000, rng=np.random.default_rng(2))
check("excess is zero", approx(res2["excess"], 0.0))

print("excess over floors: max over floors is used")
small = M.paired_counts(np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0]),
                        np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0]), grp)   # floor 0.2
res3 = M.excess_over_floors(pc, [zero, small], n_boot=2000, rng=np.random.default_rng(3))
check("max of two floors", approx(res3["max_floor"], 0.2))
check("excess uses max", approx(res3["excess"], 0.3 - 0.2))
check("floors listed", len(res3["floors"]) == 2)

print("misaligned controls are rejected")
try:
    M.excess_over_floors(pc, [pc2], n_boot=10)
    check("raises on misaligned", False)
except ValueError:
    check("raises on misaligned", True)

print("mcnemar exact")
check("no discordance -> p=1", approx(M.mcnemar_exact(0, 0), 1.0))
check("symmetric -> p=1", approx(M.mcnemar_exact(5, 5), 1.0))
# 4 vs 1: two-sided binomial tail, 2 * P(X<=1 | n=5, p=.5) = 2*(1+5)/32 = 0.375
check("4 vs 1", approx(M.mcnemar_exact(4, 1), 0.375), f"got {M.mcnemar_exact(4, 1)}")
check("10 vs 0 is small", M.mcnemar_exact(10, 0) < 0.01)
check("monotone in imbalance", M.mcnemar_exact(10, 0) < M.mcnemar_exact(7, 3))

print("paired bootstrap p-value")
p_sym = M.paired_bootstrap_p(M.paired_counts(np.array([1, 0, 1, 0]), np.array([0, 1, 0, 1]),
                                             np.arange(4)), n_boot=4000,
                             rng=np.random.default_rng(4))
check("symmetric -> large p", p_sym > 0.3, f"got {p_sym:.3f}")
big = np.concatenate([np.ones(40), np.zeros(60)])
nil = np.zeros(100)
p_asym = M.paired_bootstrap_p(M.paired_counts(big, nil, np.arange(100)), n_boot=4000,
                              rng=np.random.default_rng(5))
check("strongly asymmetric -> small p", p_asym < 0.01, f"got {p_asym:.4f}")

print("TOST equivalence")
ident = M.paired_counts(big, big.copy(), np.arange(100))
r = M.tost_equivalence(ident, margin=0.05, n_boot=3000, rng=np.random.default_rng(6))
check("identical versions are equivalent", r["equivalent"] and approx(r["diff"], 0.0))
r2 = M.tost_equivalence(M.paired_counts(big, nil, np.arange(100)), margin=0.05,
                        n_boot=3000, rng=np.random.default_rng(7))
check("40pp difference is not equivalent", not r2["equivalent"])
# a 2pp difference on 100 images should not be declared equivalent at margin 0.01
near = big.copy(); near[0] = 0; near[1] = 0
r3 = M.tost_equivalence(M.paired_counts(big, near, np.arange(100)), margin=0.01,
                        n_boot=3000, rng=np.random.default_rng(8))
check("2pp vs margin 1pp is not equivalent", not r3["equivalent"])
try:
    M.tost_equivalence(ident, margin=0.0)
    check("rejects margin 0", False)
except ValueError:
    check("rejects margin 0", True)

print("holm")
check("holm single", approx(M.holm([0.04])[0], 0.04))
h = M.holm([0.01, 0.04, 0.03])
check("holm order preserved", len(h) == 3 and h[0] <= h[2] <= h[1], f"got {h}")
check("holm smallest x m", approx(h[0], 0.03))
check("holm monotone non-decreasing in rank", h[2] >= h[0] and h[1] >= h[2])
check("holm caps at 1", approx(M.holm([0.6, 0.7])[1], 1.0))

print("input validation")
for bad in (lambda: M.paired_counts([1, 0], [1], [0, 1]),
            lambda: M.paired_counts([1, 2], [1, 0], [0, 1]),
            lambda: M.paired_counts([1, 0], [1, 0], [0, 5], n_images=2)):
    try:
        bad(); check("raises on bad input", False)
    except ValueError:
        check("raises on bad input", True)

print()
if FAIL:
    print(f"{len(FAIL)} FAILED: {FAIL}")
    sys.exit(1)
print("all tests passed")
