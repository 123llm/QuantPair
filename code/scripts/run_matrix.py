"""Run the protocol's experiment matrix one cell at a time, resumably.

The matrix itself is not invented here: every group below cites the line of
docs/feasibility.md item 10 (as relaxed on 2026-12-07) that it implements, and
the four cost reductions frozen in S4 are what make it affordable:

  reduction 2  the transfer arm and the direct-attack arm share one source image
               set, so perturbations are generated once on the released build and
               only evaluated on every other build;
  reduction 3  direct attacks on the weight-perturbation controls run at the
               primary budget plus 2/255 and 8/255;
  reduction 4  the four noise floors need evaluation only, never generation.

A cell is one process. A cell is finished when its output file holds the expected
number of records, so an interrupted run resumes by skipping what is already on
disk -- the protocol requires long runs to be resumable and this is how.

One model's records all live on one GPU (the researcher's standing rule), so each
model carries the card it belongs to and the driver refuses to run a cell on the
wrong one unless that is asked for explicitly.

Usage:
  python run_matrix.py --plan                 # the whole matrix with estimated hours
  python run_matrix.py --model A --stage attack --run
  python run_matrix.py --model A --only 'nf4vis' --run
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

# Paths come from the environment so the same matrix runs on the workstation and
# on the cluster without a second copy of this file. The defaults are the
# workstation's. On the cluster: QUANTPAIR_ROOT=~/HDD_POOL/quantpair,
# QUANTPAIR_PYTHON pointing at the interpreter, QUANTPAIR_MODEL_A at the staged
# release checkpoint.
ROOT = Path(os.environ.get("QUANTPAIR_ROOT", "/opt/quantpair"))
PY = os.environ.get("QUANTPAIR_PYTHON", str(ROOT / ".venv/bin/python"))
DATA = ROOT / "data/nips17"
RAW = ROOT / "results/raw"
LOGS = ROOT / "results/logs"
LEDGER = ROOT / "results/matrix_ledger.jsonl"

# measured, not assumed: 28.9 s/image for 200 steps on the 4B model on the 4080
# (results/logs/budgetcal_rel-untarg-eps1.log), and the probe's evaluation pass
# Per-image attack cost at 200 steps, measured. The workstation's RTX 4080 gives
# 28.9 s for the 4B model; an A100 gives about 23, so the cluster sets its own
# value rather than printing the workstation's estimate. Every build costs the
# same here because they all run as dense bfloat16 Linear layers: the gate-1 runs
# measured 47.1, 47.1 and 47.6 s for 300 evaluations of the three NF4 variants
# against 56 to 80 s on the native 4-bit path.
SEC_ATTACK_4B = float(os.environ.get("QUANTPAIR_SEC_ATTACK_A", 28.9))
SEC_ATTACK_2B = float(os.environ.get("QUANTPAIR_SEC_ATTACK_B", 16.0))
SEC_EVAL = float(os.environ.get("QUANTPAIR_SEC_EVAL", 1.2))
SEC_MATTACK = 20.0       # measured: 2.0 s/image at 30 steps, 300 steps by default
# the gradient-free arm costs one forward pass per query, so its per-image cost is
# the query budget times the cost of a query. Measured on this cluster's A100
# (code/scripts/px/smoke_square.sh, job 326894): 0.068 s for the released build and
# 0.108 s for the activation-quantised one. The larger is used for both, and it is
# an overestimate twice over -- the released build is cheaper, and the measurement
# was taken before the search moved to the margin objective, which skips the
# cross-entropy over the whole sequence and measured cheaper again. The
# workstation's 2.8 s per query is not used: the 4080 was at 16.0 of its 16.4 GB
# while producing it, so that figure is memory pressure, not the arm's cost.
SEC_SQUARE_PER_QUERY = float(os.environ.get("QUANTPAIR_SEC_SQUARE_Q", 0.108))

PRIMARY_EPS = 4.0           # protocol 3
# Which objective carries the primary endpoint. The dedicated untargeted attack
# saturates at every budget an 8-bit image can carry, so it cannot be the primary
# readout; the choice is being recorded in docs/protocol.md and this constant must
# match that record.
PRIMARY_OBJECTIVE = "targeted"
SWEEP_EPS = (2.0, 8.0)      # protocol 3
# One attack seed. The protocol asked for three random initialisations, but the
# attack starts at zero and is deterministic given the image, so the three
# seeds produced byte-identical perturbations (docs/decisions.md 47). Running
# them would have reported one run three times.
ATTACK_SEEDS = (0,)
# The weight-space controls are a different matter: their seeds perturb the
# weights, the randomness is real, and a protocol append record restored them
# from two to three. They keep three.
CONTROL_SEEDS = (0, 1, 2)
# protocol 3, the gradient-free row. Its objective is the untargeted one and its
# budget is the primary one. The query budget the row calls for was never given a
# number; it is fixed here, before any formal data, at the gradient arm's
# forward-equivalents -- 200 steps of one forward and one backward each, a backward
# costing about two forwards, so about 600 forward passes. Matched compute is what
# makes the comparison mean anything: the quantity that answers H2d is the ratio of
# gradient-free to gradient success on w8a8, read against the same ratio on the
# released build, and a ratio is only interpretable at equal budget. The published
# default of 2000 is tuned for untargeted ImageNet classification rather than for
# matched-compute use as a control. It runs on the activation-quantised build and
# its released-precision counterpart only -- decisions.md item 12 narrowed it
# there, because the weight-only builds dequantise to dense floats and have no
# mechanism for gradient masking.
SQUARE_OBJECTIVE = "untargeted"
SQUARE_QUERIES = 600
SQUARE_SOURCES = ("released", "w8a8")
SEC_SQUARE = SEC_SQUARE_PER_QUERY * SQUARE_QUERIES

MODELS = {
    "A": dict(dir=os.environ.get(
                  "QUANTPAIR_MODEL_A",
                  "/opt/quantpair/models/Qwen__Qwen3-VL-4B-Instruct"),
              gpu=os.environ.get("QUANTPAIR_GPU_A", "4080"), sec=SEC_ATTACK_4B),
    "B": dict(dir=os.environ.get("QUANTPAIR_MODEL_B",
                                 str(ROOT / "models/Qwen__Qwen3-VL-2B-Instruct")),
              gpu=os.environ.get("QUANTPAIR_GPU_B", "5080"), sec=SEC_ATTACK_2B),
}

# Only the weight-space controls need a residual on disk: they transform r before
# adding it back. An NF4 build does not -- load_build replaces its 4-bit modules
# with dense ones in memory, which is exact and writes nothing.
RESIDUAL = str(ROOT / "data/residuals/nf4both_4b_f32.safetensors")


@dataclass(frozen=True)
class Build:
    """One model version. `kind`/`comp` are the registry's own names."""
    kind: str
    comp: str = "none"
    extra: tuple = ()          # further argv shared by attack.py and run_version.py
    eval_only: bool = False    # a noise floor: evaluated, never attacked
    dtype: str = "released"
    only_model: str = ""       # a factor expanded on one model only (protocol 1)


# the deployment builds, protocol 2
DEPLOY = {
    "released": Build("released", "none"),
    # dense by default: load_build replaces the 4-bit modules with dense Linear
    # layers holding exactly what they would have produced
    "nf4both": Build("nf4", "both"),
    "nf4lm": Build("nf4", "lm"),
    "nf4vis": Build("nf4", "vis"),
    "awq": Build("compressed", "none",
                 ("--reference", MODELS["A"]["dir"]), only_model="A"),
    "gptq": Build("compressed", "none",
                  ("--reference", MODELS["A"]["dir"]), only_model="A"),
    "w8a8": Build("w8a8", "both", ("--act_mode", "dynamic"), only_model="A"),
}
# the checkpoint directory differs from the release for the published formats
NATIVE_DIR = {"awq": str(ROOT / "models/Qwen3-VL-4B-AWQ"),
              "gptq": str(ROOT / "models/Qwen3-VL-4B-GPTQ")}

# the weight-space controls, formalization.md 1; all from the NF4 residual
# (protocol append record 2026-12-08), all on model A only
CONTROLS = {"mid": Build("control", "both", ("--residual", RESIDUAL, "--control", "id"),
                         only_model="A"),
            "mneg": Build("control", "both", ("--residual", RESIDUAL, "--control", "neg"),
                          only_model="A")}
for _s in CONTROL_SEEDS:
    CONTROLS[f"mrand{_s}"] = Build(
        "control", "both",
        ("--residual", RESIDUAL, "--control", "rand", "--seed", str(_s)), only_model="A")
    CONTROLS[f"mshuf{_s}"] = Build(
        "control", "both",
        ("--residual", RESIDUAL, "--control", "shuf", "--seed", str(_s)), only_model="A")

# The half-precision noise floor, two variants (feasibility item 2, point 5).
# Named for what they actually change, because neither isolates storage on its
# own: loading the released bfloat16 weights as float32 widens them exactly, so
# the values are untouched and only the arithmetic differs, while float16 rounds
# the values AND changes the arithmetic. Reporting both still brackets the floor,
# and section VIII says plainly that the storage-only variant is not separable
# here without a kernel that stores one width and computes in another.
FLOORS = {
    "mhalf_fp32": Build("released", "none", eval_only=True, dtype="fp32"),
    "mhalf_fp16": Build("released", "none", eval_only=True, dtype="fp16"),
}

BUILDS = {**DEPLOY, **CONTROLS, **FLOORS}

# which versions a transferred perturbation is evaluated on (reduction 2 and 4)
def eval_targets(model: str) -> list[str]:
    return [n for n, b in BUILDS.items()
            if not b.only_model or b.only_model == model]


@dataclass
class Cell:
    stage: str
    name: str
    cmd: list
    out: Path
    n_expected: int
    est_sec: float
    group: str = ""
    extra_done: list = field(default_factory=list)

    def done(self) -> bool:
        for p in [self.out, *self.extra_done]:
            if not p.exists():
                return False
            if p.is_dir():
                if len(list(p.glob("*.png"))) < self.n_expected:
                    return False
            else:
                n = sum(1 for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip())
                if n < self.n_expected:
                    return False
        return True


def manifest_for(split: str) -> Path:
    return DATA / f"manifest_{split}.jsonl"


def n_items(split: str) -> int:
    return sum(1 for ln in manifest_for(split).read_text(encoding="utf-8").splitlines()
               if ln.strip())


def attack_args(name: str, b: Build) -> list:
    d = list(b.extra)
    if name in NATIVE_DIR:
        return ["--build", b.kind, "--component", b.comp, "--model", NATIVE_DIR[name]] + d
    return ["--build", b.kind, "--component", b.comp] + d


def eval_args(name: str, b: Build) -> list:
    d = ["--kind", b.kind, "--variant", b.comp, "--dtype", b.dtype, "--tag", name]
    d += list(b.extra)
    if name in NATIVE_DIR:
        d += ["--model", NATIVE_DIR[name]]
    return d


def attack_cell(model: str, src: str, objective: str, eps: float, seed: int,
                split: str, group: str) -> Cell:
    m = MODELS[model]
    b = BUILDS[src]
    # the split lives in the directory, not in the cell name: a probe run and a
    # formal run would otherwise write to the same files, and the name stays
    # parseable by the analysis scripts
    tag = f"{model}-{src}-{objective}-eps{eps:g}-s{seed}"
    out = RAW / "attack" / split / tag
    cmd = [PY, str(ROOT / "code/attacks/attack.py"),
           "--model", m["dir"], "--manifest", str(manifest_for(split)),
           "--out_dir", str(out), "--objective", objective,
           "--eps", f"{eps:g}", "--steps", "200", "--seed", str(seed), "--tag", tag]
    cmd += attack_args(src, b)
    n = n_items(split)
    return Cell("attack", tag, cmd, out / "images", n, n * m["sec"], group,
                [out / "manifest_adv.jsonl"])


def mattack_cell(model: str, split: str) -> Cell:
    """The transfer arm. Cheap next to the white-box arms (two small CLIP models,
    no victim forward pass) and victim-independent, so it is generated once."""
    m = MODELS[model]
    tag = f"{model}-mattack-b16+b32-eps16-s0"
    out = RAW / "attack" / split / tag
    n = n_items(split)
    cmd = [PY, str(ROOT / "code/attacks/transfer_mattack.py"),
           "--model", m["dir"], "--manifest", str(manifest_for(split)),
           "--targets", str(manifest_for("calib")),
           "--out_dir", str(out), "--tag", tag]
    return Cell("attack", tag, cmd, out / "images", n, n * SEC_MATTACK, "mattack",
                [out / "manifest_adv.jsonl"])


def square_cell(model: str, src: str, split: str) -> Cell:
    """The gradient-free arm (protocol 3). Only the activation-quantised build
    rounds its activations, so only there can a straight-through gradient be a
    poor guide; `released` is the paired reference that says how much a
    query-based search gives up in general, so that a lower number on w8a8 is read
    against it rather than against the gradient attack alone."""
    m = MODELS[model]
    b = BUILDS[src]
    tag = f"{model}-{src}-square-eps{PRIMARY_EPS:g}-s0"
    out = RAW / "attack" / split / tag
    cmd = [PY, str(ROOT / "code/attacks/square.py"),
           "--model", m["dir"], "--manifest", str(manifest_for(split)),
           "--out_dir", str(out), "--objective", SQUARE_OBJECTIVE,
           "--eps", f"{PRIMARY_EPS:g}", "--queries", str(SQUARE_QUERIES),
           "--seed", "0", "--tag", tag]
    cmd += attack_args(src, b)
    n = n_items(split)
    return Cell("attack", tag, cmd, out / "images", n, n * SEC_SQUARE, "square",
                [out / "manifest_adv.jsonl"])


def eval_cell(model: str, attack_tag: str, target: str, which: str, group: str,
              split: str = "main") -> Cell:
    """Evaluate one build on one image set. `which` is adv or clean."""
    m = MODELS[model]
    b = BUILDS[target]
    tag = f"{attack_tag}--on-{target}-{which}"
    out = RAW / "eval" / split / f"{tag}.jsonl"
    man = RAW / "attack" / split / attack_tag / f"manifest_{which}.jsonl"
    cmd = [PY, str(ROOT / "code/eval/run_version.py"),
           "--model", m["dir"], "--manifest", str(man), "--out", str(out)]
    cmd += eval_args(target, b)
    n = n_items(split)
    return Cell("eval", tag, cmd, out, n, n * SEC_EVAL, group)


def build_matrix(model: str, split: str = "main") -> list:
    """The matrix of feasibility item 10, group by group."""
    cells: list = []
    mine = eval_targets(model)
    attackable = [n for n in mine if not BUILDS[n].eval_only]

    def attack_then_eval(src, obj, eps, seed, group, targets):
        c = attack_cell(model, src, obj, eps, seed, split, group)
        cells.append(c)
        for t in targets:
            cells.append(eval_cell(model, c.name, t, "adv", group, split))
        cells.append(eval_cell(model, c.name, src, "clean", group, split))

    # line 1, transfer arm: the released build is the source, every version is a
    # target; three seeds at the primary budget for both white-box objectives
    for obj in ("untargeted", "targeted"):
        for seed in ATTACK_SEEDS:
            attack_then_eval("released", obj, PRIMARY_EPS, seed, "transfer", mine)

    # line 1, third attack class: perturbations from an ensemble of public image
    # encoders that never see any build. Its budget and step count are the public
    # implementation's defaults, not this paper's ladder (protocol 3), so it is a
    # cell of its own rather than a column of the sweep.
    c = mattack_cell(model, split)
    cells.append(c)
    for t in mine:
        cells.append(eval_cell(model, c.name, t, "adv", "mattack", split))
    cells.append(eval_cell(model, c.name, "released", "clean", "mattack", split))

    # line 2, budget sweep: one model, ONE attack class, the two further budgets.
    # The one class is the primary endpoint's, as the frozen matrix says; running
    # both would double this group for no gain.
    if model == "A":
        for eps in SWEEP_EPS:
            attack_then_eval("released", PRIMARY_OBJECTIVE, eps, 0, "sweep", mine)

    # line 3, direct-attack arm: each DEPLOYMENT build attacked on itself, and
    # then evaluated on every other deployment build as well. The diagonal answers
    # "is this build harder to attack"; the off-diagonal answers the question the
    # third innovation is about -- what an adversary gets who does not know which
    # build the device runs. Evaluating only on the source leaves that matrix empty
    # (Fig. 7), so the targets are the deployment builds rather than [src] alone.
    # The controls are line 4 and must not be counted here as well.
    deploy_targets = [n for n in mine if n in DEPLOY]
    for src in [n for n in attackable if n in DEPLOY and n != "released"]:
        attack_then_eval(src, PRIMARY_OBJECTIVE, PRIMARY_EPS, 0, "direct",
                         deploy_targets)

    # line 4 of the attack table, the gradient-free arm. Each of its two builds is
    # attacked on itself: the comparison that answers H2d is within a build,
    # gradient against gradient-free, so a cross-build cell would cost queries
    # without adding evidence.
    if model == "A":
        for src in SQUARE_SOURCES:
            c = square_cell(model, src, split)
            cells.append(c)
            cells.append(eval_cell(model, c.name, src, "adv", "square", split))
            cells.append(eval_cell(model, c.name, src, "clean", "square", split))

    # line 4 (relaxed 2026-12-07), direct attacks on the weight-space controls at
    # the primary budget and the two sweep budgets. The seven versions are the
    # three random-noise seeds, the three permutation seeds and the negated
    # residual; the identity control is a self-check whose weights equal the NF4
    # build's, so its direct attack is that build's and is not repeated.
    for src in [n for n in attackable if n in CONTROLS and n != "mid"]:
        for eps in (PRIMARY_EPS, *SWEEP_EPS):
            attack_then_eval(src, PRIMARY_OBJECTIVE, eps, 0, "control-direct", [src])

    # every version needs the clean images too: the denominator of the transfer
    # rate and the clean accuracy of table 1. The eval-only noise floors are
    # reached only here.
    first = f"{model}-released-{PRIMARY_OBJECTIVE}-eps{PRIMARY_EPS:g}-s0"
    for t in mine:
        cells.append(eval_cell(model, first, t, "clean", "clean", split))

    # line 5, the attack-run-precision factor: the same source perturbation
    # recomputed in single precision (protocol 3, "攻击运行精度")
    if model == "B":
        c = attack_cell(model, "released", "untargeted", PRIMARY_EPS, 0, split, "fp32attack")
        c.cmd += ["--attack_dtype", "fp32"]
        c.name += "-fp32"
        c.out = RAW / "attack" / split / c.name / "images"
        c.cmd[c.cmd.index("--out_dir") + 1] = str(RAW / "attack" / split / c.name)
        c.extra_done = [RAW / "attack" / split / c.name / "manifest_adv.jsonl"]
        cells.append(c)
        for t in mine:
            cells.append(eval_cell(model, c.name, t, "adv", "fp32attack", split))
    return cells


def check_gpu(model: str, allow: bool):
    """One model's records all live on one kind of card (the researcher's rule).
    Moving a model to another kind means setting QUANTPAIR_GPU_<model> on purpose,
    which shows up in the command line and so in the run record."""
    want = MODELS[model]["gpu"]
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=30).stdout
    except Exception as e:                      # no driver here: let the cell fail loudly
        print(f"  (could not read the GPU name: {e})")
        return
    if want not in out:
        msg = (f"model {model} belongs on the {want} (one model's records stay on one "
               f"card); this machine reports {out.strip()!r}")
        if not allow:
            raise SystemExit("REFUSED: " + msg)
        print("  WARNING, running anyway: " + msg)


def run_cell(c: Cell) -> dict:
    LOGS.mkdir(parents=True, exist_ok=True)
    log = LOGS / f"matrix_{c.name}.log"
    t0 = time.time()
    with log.open("w", encoding="utf-8") as fh:
        p = subprocess.run(c.cmd, stdout=fh, stderr=subprocess.STDOUT)
    rec = dict(name=c.name, stage=c.stage, group=c.group, returncode=p.returncode,
               seconds=round(time.time() - t0, 1), log=str(log),
               finished=time.strftime("%Y-%m-%dT%H:%M:%S"), complete=c.done())
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with LEDGER.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="A", choices=list(MODELS))
    ap.add_argument("--split", default="main", choices=["main", "probe", "calib"])
    ap.add_argument("--stage", default="all", choices=["all", "attack", "eval"])
    ap.add_argument("--group", default="", help="only this group of the matrix")
    ap.add_argument("--pre", action="store_true",
                    help="the S11 pre-experiment subset: the primary objective, one "
                         "seed, one budget, and only the groups gates 0 to 4 read. "
                         "Direct attacks on the weight-space controls are an S12 "
                         "group: the gates use those controls only as noise floors "
                         "on the transfer arm, which the transfer group covers.")
    ap.add_argument("--only", default="", help="regular expression on the cell name")
    ap.add_argument("--exclude", default="",
                    help="regular expression on the cell name to leave out, for "
                         "builds whose checkpoint is not staged on this machine yet")
    ap.add_argument("--keep_going", action="store_true",
                    help="record a failed cell and carry on instead of stopping. "
                         "Only for a run where some builds are known to be missing; "
                         "the default is to stop, because a cell that fails for an "
                         "unexpected reason should not be buried under later output.")
    ap.add_argument("--plan", action="store_true", help="print the matrix and stop")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--max_cells", type=int, default=0)
    ap.add_argument("--allow_gpu_mismatch", action="store_true")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1,
                    help="split the pending work across this many processes on one "
                         "card. The split is by attack cell, so an evaluation always "
                         "runs in the same shard as the attack whose images it reads.")
    a = ap.parse_args()

    cells = build_matrix(a.model, a.split)
    if a.pre:
        keep = (f"-{PRIMARY_OBJECTIVE}-eps{PRIMARY_EPS:g}-s0", "-mattack-")
        groups = {"transfer", "mattack", "direct", "clean"}
        cells = [c for c in cells
                 if c.group in groups and any(k in c.name for k in keep)]
    if a.stage != "all":
        cells = [c for c in cells if c.stage == a.stage]
    if a.group:
        cells = [c for c in cells if c.group == a.group]
    if a.only:
        rx = re.compile(a.only)
        cells = [c for c in cells if rx.search(c.name)]
    if a.exclude:
        rx = re.compile(a.exclude)
        cells = [c for c in cells if not rx.search(c.name)]

    if a.nshards > 1:
        def owner(c):
            return c.name.split("--on-")[0]      # the attack cell this belongs to
        tags = sorted({owner(c) for c in cells})
        mine_tags = {t for i, t in enumerate(tags) if i % a.nshards == a.shard}
        cells = [c for c in cells if owner(c) in mine_tags]
        print(f"shard {a.shard} of {a.nshards}: {len(mine_tags)} attack cells, "
              f"{len(cells)} cells in all")
    todo = [c for c in cells if not c.done()]
    by_group: dict = {}
    for c in cells:
        g = by_group.setdefault(c.group, dict(n=0, left=0, sec=0.0, sec_left=0.0))
        g["n"] += 1
        g["sec"] += c.est_sec
        if not c.done():
            g["left"] += 1
            g["sec_left"] += c.est_sec
    print(f"model {a.model} on the {MODELS[a.model]['gpu']}, split {a.split}: "
          f"{len(cells)} cells, {len(todo)} not finished")
    print(f"{'group':<16}{'cells':>7}{'left':>7}{'est h':>9}{'h left':>9}")
    for g, v in by_group.items():
        print(f"{g or '-':<16}{v['n']:>7}{v['left']:>7}"
              f"{v['sec']/3600:>9.1f}{v['sec_left']/3600:>9.1f}")
    tot = sum(v["sec"] for v in by_group.values())
    left = sum(v["sec_left"] for v in by_group.values())
    print(f"{'total':<16}{len(cells):>7}{len(todo):>7}{tot/3600:>9.1f}{left/3600:>9.1f}")

    if a.plan or not a.run:
        for c in todo[:12]:
            print("  next:", c.name)
        if len(todo) > 12:
            print(f"  ... and {len(todo)-12} more")
        if not a.run:
            print("\n(nothing run; pass --run)")
        return

    check_gpu(a.model, a.allow_gpu_mismatch)
    n = a.max_cells or len(todo)
    failed: list = []
    for i, c in enumerate(todo[:n], 1):
        print(f"[{i}/{n}] {c.name}  (~{c.est_sec/60:.0f} min)", flush=True)
        if c.done():
            print("   already finished, skipped", flush=True)
            continue
        rec = run_cell(c)
        print(f"   returncode {rec['returncode']} in {rec['seconds']/60:.1f} min, "
              f"complete={rec['complete']}", flush=True)
        if rec["returncode"] != 0 or not rec["complete"]:
            if not a.keep_going:
                print(f"   STOPPING: see {rec['log']}", flush=True)
                sys.exit(1)
            failed.append(c.name)
            print(f"   FAILED, carrying on: see {rec['log']}", flush=True)
    if failed:
        print(f"done, with {len(failed)} failed cells:")
        for n in failed:
            print("   " + n)
        sys.exit(2)
    print("done")


if __name__ == "__main__":
    main()
