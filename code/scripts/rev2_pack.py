"""Pack what the workstation needs from the A100 units: records without the logit
probe, the attack logs, and the rho each dosed build reported. Run on the A100."""
import json, re, tarfile, io
from pathlib import Path
R = Path("/srv/quantpair")
out = R / "rev2_pull.tgz"
rho = {}
for f in sorted((R / "logs/rev2").glob("ev.*.adv.log")):
    m = re.search(r"'rho': ([0-9.]+)", f.read_text(errors="ignore"))
    if m:
        _, tag, build, _ = f.stem.split(".", 3)
        rho[f"{tag}.{build}"] = float(m.group(1))
with tarfile.open(out, "w:gz") as t:
    def add(name, text):
        b = text.encode("utf-8"); ti = tarfile.TarInfo(name); ti.size = len(b); t.addfile(ti, io.BytesIO(b))
    n = 0
    for f in sorted((R / "results/raw/eval/rev2").glob("*.jsonl")):
        rows = []
        for ln in f.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln); r.pop("logit_probe", None); rows.append(json.dumps(r, ensure_ascii=False))
        add(f"rev2_a100/{f.name}", "\n".join(rows) + "\n"); n += 1
    for d in sorted((R / "results/raw/attack/rev2").glob("*")):
        for name in ("attack_log.jsonl",):
            if (d / name).exists():
                add(f"rev2_a100_logs/{d.name}.attack_log.jsonl", (d / name).read_text(encoding="utf-8"))
    add("rev2_a100/dose_rho.json", json.dumps(rho, indent=1))
    add("rev2_a100/sched.out", (R / "logs/rev2_sched.out").read_text())
print("packed", n, "record files,", out.stat().st_size, "bytes")
