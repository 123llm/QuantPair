"""Save the residual of each component-level NF4 build.

With a residual on disk, an NF4 build can be evaluated on the same dense path as
every other build: release + residual reproduces its weights exactly (checked by
verify_controls.py) while the modules stay ordinary dense Linear layers. Without
one, the build runs bitsandbytes' 4-bit modules, which dequantize inside every
forward -- a different numerical path from the one the protocol compares on
(docs/protocol.md 2).

  python make_residuals.py --model <release dir> --out_dir data/residuals \
      [--components both,lm,vis]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import registry as RG  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out_dir", default="data/residuals")
    ap.add_argument("--components", default="both,lm,vis")
    ap.add_argument("--tag", default="4b")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {}
    for comp in [c.strip() for c in a.components.split(",") if c.strip()]:
        f = out_dir / f"nf4{comp}_{a.tag}_f32.safetensors"
        if f.exists():
            print(f"  {comp}: {f} already exists, left alone")
            report[comp] = dict(file=str(f), status="already present")
            continue
        spec = RG.BuildSpec(name=f"nf4{comp}", kind="nf4", model_dir=a.model,
                            reference_dir=a.model, component=comp)
        info = RG.extract_residual(spec, str(f), device=a.device)
        print(f"  {comp}: {info}")
        # extract_residual already reports the file it wrote, so passing it
        # again here raised TypeError after the 16 GB file was safely on disk
        report[comp] = {"file": str(f), **info}
    (out_dir / "residuals_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {out_dir / 'residuals_report.json'}")


if __name__ == "__main__":
    main()
