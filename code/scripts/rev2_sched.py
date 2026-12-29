"""Second-review runs on the lab A100: every arm of each comparison on one card.

Model B's formal records were produced on an RTX 4080 and model A's on another
A100, so nothing here is compared against those records. Each unit below carries
its own reference arm (the plain 200-step attack on the released weights,
regenerated here) and every gap is formed between cells of the same unit.

  unit B   attack-strength ladder and two adaptive attackers, Qwen3-VL-2B, 600 images
  unit A   a dose ladder on the second encoder, Qwen3-VL-4B, 300 images
  unit C   a third model with a different vision encoder, 300 images

A small scheduler rather than a shell loop: attack shards, the merge that follows
them and the evaluations that follow the merge are tasks with dependencies, at
most --par of them run at once, and a finished task leaves a marker so a restart
resumes instead of repeating.

  python rev2_sched.py --units B,A --par 6
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path("/srv/quantpair")
PY = "/srv/quantpair/.venv/bin/python"
MODELS = dict(
    B="models/Qwen__Qwen3-VL-2B-Instruct",
    A="/srv/quantpair/models/Qwen__Qwen3-VL-4B-Instruct",
    C="/srv/quantpair/models/Qwen__Qwen2.5-VL-7B-Instruct",
)
MAN = "data/nips17/manifest_main.jsonl"
# images per forward pass; one value per unit, so every arm of a comparison runs
# through the same batched kernels
BATCH = dict(B=20, A=12, C=8)
ATK, EV, MARK, LOG = "results/raw/attack/rev2", "results/raw/eval/rev2", "results/rev2_markers", "logs/rev2"

BUILDS = {
    "released": "--kind released --variant none",
    "nf4vis": "--kind nf4 --variant vis",
    "nf4both": "--kind nf4 --variant both",
    "nf4lm": "--kind nf4 --variant lm",
}
# doses on the image pathway's nn.Linear weights only: the support NF4 has
for b in (8, 6, 5, 4, 3):
    BUILDS[f"rtn{b}"] = (f"--kind visdose --dose_scope vislinear --dose_mode rtn "
                         f"--dose_level {b} --seed 0")
for lv in ("0.01", "0.025", "0.05", "0.095", "0.15", "0.25"):
    BUILDS["noise" + lv[2:]] = (f"--kind visdose --dose_scope vislinear --dose_mode noise "
                                f"--dose_level {lv} --seed 0")

DEPLOY = ["released", "nf4vis", "nf4both", "nf4lm"]
LADDER = ["rtn8", "rtn6", "rtn5", "rtn4", "rtn3",
          "noise01", "noise025", "noise05", "noise095", "noise15", "noise25"]
UNSEEN = ["rtn5", "noise095"]

# tag: (unit, limit, shards, attack arguments, builds evaluated on adv, builds evaluated on clean)
CELLS = {
    # the reference arm and the strength ladder
    "B2-s200":   ("B", 600, 1, "--members released --eps 4 --steps 200", DEPLOY + UNSEEN, DEPLOY),
    "B2-eps16":  ("B", 300, 1, "--members released --eps 16 --steps 200", DEPLOY, []),
    "B2-s800":   ("B", 120, 1, "--members released --eps 4 --steps 800", DEPLOY, []),
    # the dose ladder on the second encoder
    "A2-s200":   ("A", 200, 1, "--members released --eps 4 --steps 200", DEPLOY + LADDER, ["released", "nf4vis"] + LADDER),
    # two adversaries who expect the image pathway to be disturbed
    "B2-ensnf4": ("B", 300, 1, "--members released,nf4vis --eps 4 --steps 200", DEPLOY + UNSEEN, []),
    "B2-eot095": ("B", 300, 1, "--members released,noise:0.095:resample --eps 4 --steps 200", DEPLOY + UNSEEN, []),
    "B2-rand1":  ("B", 300, 1, "--members released --eps 4 --steps 200 --init random --seed 1", DEPLOY, []),
    "B2-s50":    ("B", 300, 1, "--members released --eps 4 --steps 50", DEPLOY, []),
    "C2-s200":   ("C", 300, 1, "--members released --eps 4 --steps 200", DEPLOY + ["rtn8", "rtn5", "rtn4", "noise05", "noise095"],
                  DEPLOY + ["rtn8", "rtn5", "rtn4", "noise05", "noise095"]),
    "C2-dirvis": ("C", 300, 1, "--members nf4vis --eps 4 --steps 200", ["released", "nf4vis"], []),
}


def tasks_for(units, only):
    out = []   # (name, deps, command, logfile)
    for tag, (unit, limit, shards, args, adv_builds, clean_builds) in CELLS.items():
        if unit not in units or (only and tag not in only):
            continue
        model, d = MODELS[unit], f"{ATK}/{tag}"
        base = (f"{PY} code/attacks/attack_rev.py --model {model} --manifest {MAN} "
                f"--out_dir {d} --limit {limit} --tag {tag} --batch {BATCH[unit]} {args}")
        names = []
        for k in range(shards):
            n = f"atk.{tag}.{k}of{shards}"
            out.append((n, [], f"{base} --shard {k}/{shards}", f"{LOG}/{n}.log"))
            names.append(n)
        m = f"merge.{tag}"
        out.append((m, names, f"{base} --merge", f"{LOG}/{m}.log"))
        for which, builds, lim in (("adv", adv_builds, limit), ("clean", clean_builds, min(limit, 200))):
            for b in builds:
                n = f"ev.{tag}.{b}.{which}"
                cmd = (f"{PY} code/eval/run_version.py --model {model} {BUILDS[b]} --tag {b} "
                       f"--manifest {d}/manifest_{which}.jsonl --limit {lim} "
                       f"--out {EV}/{tag}--on-{b}-{which}.jsonl")
                out.append((n, [m], cmd, f"{LOG}/{n}.log"))
    return out


def slim():
    """Records without the 1024-number logit probe: what the link home can carry."""
    dst = ROOT / (EV + "_slim")
    dst.mkdir(parents=True, exist_ok=True)
    for f in sorted((ROOT / EV).glob("*.jsonl")):
        rows = []
        for ln in f.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                r.pop("logit_probe", None)
                rows.append(json.dumps(r, ensure_ascii=False))
        (dst / f.name).write_text("\n".join(rows) + "\n", encoding="utf-8")
    logs = ROOT / (ATK + "_logs")
    logs.mkdir(parents=True, exist_ok=True)
    for d in sorted((ROOT / ATK).glob("*")):
        if (d / "attack_log.jsonl").exists():
            (logs / f"{d.name}.attack_log.jsonl").write_text(
                (d / "attack_log.jsonl").read_text(encoding="utf-8"), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--units", default="B,A")
    ap.add_argument("--only", default="")
    ap.add_argument("--par", type=int, default=6)
    a = ap.parse_args()
    os.chdir(ROOT)
    env = dict(os.environ, QUANTPAIR_IMAGE_FROM="/opt/quantpair/",
               QUANTPAIR_IMAGE_TO=str(ROOT), PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    for d in (ATK, EV, MARK, LOG):
        Path(d).mkdir(parents=True, exist_ok=True)
    tasks = tasks_for(a.units.split(","), [x for x in a.only.split(",") if x])
    done = {n for n, *_ in tasks if Path(MARK, n + ".done").exists()}
    failed, running = set(), {}
    print(f"{len(tasks)} tasks, {len(done)} already done, par {a.par}", flush=True)
    while True:
        for n, p in list(running.items()):
            rc = p.poll()
            if rc is None:
                continue
            del running[n]
            if rc == 0:
                Path(MARK, n + ".done").write_text(time.strftime("%F %T"))
                done.add(n)
                print(f"{time.strftime('%H:%M:%S')} done   {n}", flush=True)
            else:
                failed.add(n)
                print(f"{time.strftime('%H:%M:%S')} FAILED {n} (rc {rc})", flush=True)
        for n, deps, cmd, log in tasks:
            if len(running) >= a.par:
                break
            if n in done or n in failed or n in running or not all(d in done for d in deps):
                continue
            running[n] = subprocess.Popen(cmd, shell=True, env=env, stdout=open(log, "w"),
                                          stderr=subprocess.STDOUT)
            print(f"{time.strftime('%H:%M:%S')} start  {n}", flush=True)
        if not running:
            break
        time.sleep(5)
    slim()
    left = [n for n, *_ in tasks if n not in done]
    print(f"finished: {len(done)}/{len(tasks)} done, {len(failed)} failed, "
          f"{len(left) - len(failed)} blocked", flush=True)


if __name__ == "__main__":
    main()
