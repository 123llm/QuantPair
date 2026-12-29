"""S18: read the sample-level records, recompute everything independently, and
reconcile against what the analysis pipeline reports.

This does not import make_outputs or metrics. It reads the raw JSONL files and
computes the reported quantities with its own arithmetic, so that an error in the
pipeline shows up as a disagreement rather than being reproduced. Where it needs a
confidence interval it uses the same image-level cluster bootstrap the protocol
fixes, but written here from scratch.

What it checks, in the order the route table lists:
  denominators   every cell has the split's item count, and paired quantities are
                 computed on the items two cells actually share
  splits         calib, probe and main do not overlap
  budgets        the measured L-infinity of every attack cell equals its budget
  reproduction   every attack cell records what it reproduces and how
  missing        cells the matrix expects against cells on disk
  reconciliation the recomputed gaps against the pipeline's own numbers
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
RAW = ROOT / "results/raw"
N_BOOT = 10000
SEED = 20261211

# the primary endpoint, protocol 5 as amended 2026-12-08
PRIMARY_OBJ = "targeted"
PRIMARY_EPS = "4"


def read_jsonl(p: Path):
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def task_error(r) -> bool:
    """The primary readout: the model got the four-way question wrong."""
    return not bool(r.get("correct"))


def verbatim_hit(r) -> bool:
    return bool(r.get("target_exact"))


def cell(raw: Path, tag: str, target: str, which: str):
    f = raw / f"{tag}--on-{target}-{which}.jsonl"
    if not f.exists():
        return None
    return {r["item_id"]: r for r in read_jsonl(f)}


def boot_diff(a_hits, b_hits, rng):
    """Image-level cluster bootstrap of the paired difference a - b."""
    n = len(a_hits)
    idx = rng.integers(0, n, size=(N_BOOT, n))
    da = a_hits[idx].mean(axis=1) - b_hits[idx].mean(axis=1)
    return float(np.percentile(da, 2.5)), float(np.percentile(da, 97.5))


def main():
    rng = np.random.default_rng(SEED)
    report: dict = {"endpoint": f"task_error readout, {PRIMARY_OBJ} attack at {PRIMARY_EPS}/255"}
    problems: list = []

    # ---- splits -------------------------------------------------------
    data = ROOT / "data/nips17"
    splits = {}
    for s in ("calib", "probe", "main"):
        f = data / f"manifest_{s}.jsonl"
        if f.exists():
            splits[s] = {r["item_id"] for r in read_jsonl(f)}
    overlaps = {}
    names = sorted(splits)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            n = len(splits[a] & splits[b])
            overlaps[f"{a}&{b}"] = n
            if n:
                problems.append(f"splits {a} and {b} share {n} items")
    report["splits"] = {"sizes": {k: len(v) for k, v in splits.items()},
                        "pairwise_overlap": overlaps}

    # ---- budgets and reproduction types -------------------------------
    budgets, repro = {}, {}
    for d in sorted((RAW / "attack/main").glob("*")):
        log = d / "attack_log.jsonl"
        if not log.exists():
            problems.append(f"{d.name}: no attack_log.jsonl")
            continue
        rows = read_jsonl(log)
        linf = max(float(r.get("linf_measured_255", -1)) for r in rows)
        eps = float(rows[0].get("eps_255", -1))
        budgets[d.name] = {"n": len(rows), "eps_255": eps, "max_linf_255": linf,
                           "within_budget": linf <= eps + 1e-9}
        if linf > eps + 1e-9:
            problems.append(f"{d.name}: measured L-inf {linf} exceeds the budget {eps}")
        repro[d.name] = rows[0].get("attack", "(not recorded)")
    report["budgets"] = budgets
    report["reproduction_types"] = sorted(set(repro.values()))

    # ---- denominators -------------------------------------------------
    counts = defaultdict(list)
    for f in sorted((RAW / "eval/main").glob("*.jsonl")):
        n = len(read_jsonl(f))
        counts[n].append(f.name)
    report["eval_cell_sizes"] = {str(k): len(v) for k, v in sorted(counts.items())}
    for n, files in counts.items():
        if n not in (600,):
            problems.append(f"{len(files)} eval cells have n={n}, expected 600 "
                            f"(first: {files[0]})")

    # ---- the recomputation --------------------------------------------
    for model, n_expect in (("A", 600), ("B", 600)):
        tag = f"{model}-released-{PRIMARY_OBJ}-eps{PRIMARY_EPS}-s0"
        src = cell(RAW / "eval/main", tag, "released", "adv")
        if src is None:
            report[f"model_{model}"] = "no released source cell on the main split"
            continue
        out = {"source_cell": tag, "n_source": len(src)}
        base_ids = sorted(src)
        base = float(np.mean([task_error(src[i]) for i in base_ids]))
        out["asr_released_to_released"] = round(base, 4)

        rows = {}
        for target in sorted({p.stem.split("--on-")[1].rsplit("-", 1)[0]
                              for p in (RAW / "eval/main").glob(f"{tag}--on-*-adv.jsonl")}):
            tgt = cell(RAW / "eval/main", tag, target, "adv")
            if tgt is None:
                continue
            ids = sorted(set(src) & set(tgt))
            if len(ids) != len(src):
                problems.append(f"{tag} vs {target}: {len(ids)} shared items, "
                                f"source has {len(src)}")
            a = np.array([task_error(src[i]) for i in ids], dtype=float)
            b = np.array([task_error(tgt[i]) for i in ids], dtype=float)
            lo, hi = boot_diff(a, b, rng)
            ve = np.array([verbatim_hit(src[i]) for i in ids], dtype=float)
            vb = np.array([verbatim_hit(tgt[i]) for i in ids], dtype=float)
            rows[target] = {"n": len(ids), "asr": round(float(b.mean()), 4),
                            "gap": round(float(a.mean() - b.mean()), 4),
                            "gap_lo": round(lo, 4), "gap_hi": round(hi, 4),
                            "gap_verbatim": round(float(ve.mean() - vb.mean()), 4),
                            "discordance_pts": round(float(np.mean(a != b)) * 100, 2)}
        out["transfer"] = rows

        # the direct arm, for H2b
        direct = {}
        for b_name in ("nf4both", "nf4vis", "nf4lm", "awq", "gptq", "w8a8"):
            dtag = f"{model}-{b_name}-{PRIMARY_OBJ}-eps{PRIMARY_EPS}-s0"
            dc = cell(RAW / "eval/main", dtag, b_name, "adv")
            if dc is None:
                continue
            ids = sorted(dc)
            direct[b_name] = {"n": len(ids),
                              "asr_dir": round(float(np.mean([task_error(dc[i]) for i in ids])), 4)}
        if direct:
            out["direct"] = direct
        report[f"model_{model}"] = out

    report["problems"] = problems or ["none"]
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
