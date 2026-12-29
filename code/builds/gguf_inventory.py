"""List what a GGUF file actually quantizes, tensor by tensor.

For the paper's central claim this is the decisive fact about the format most
used for on-device deployment: the language model ships with 4-bit tensors while
the vision part ships in a separate file whose published tiers are 16- or 8-bit
only. Reading the files says so directly, with no name mapping and no inference.

Usage:
  python gguf_inventory.py --files a.gguf b.gguf [--out inv.json]
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def inventory(path: Path) -> dict:
    from gguf import GGUFReader
    r = GGUFReader(str(path))
    rows = []
    for t in r.tensors:
        qt = t.tensing_type if hasattr(t, "tensing_type") else t.tensor_type
        rows.append(dict(name=t.name, qtype=getattr(qt, "name", str(qt)),
                         shape=[int(x) for x in t.shape],
                         n_elements=int(t.n_elements),
                         n_bytes=int(t.n_bytes)))
    by_type = Counter(x["qtype"] for x in rows)
    bytes_by_type = Counter()
    for x in rows:
        bytes_by_type[x["qtype"]] += x["n_bytes"]
    # four-bit tiers, by the names the format uses
    four_bit = {k: v for k, v in by_type.items() if "Q4" in k or "IQ4" in k or "Q4_K" in k}
    return dict(file=path.name, size_bytes=path.stat().st_size,
                n_tensors=len(rows), by_qtype=dict(by_type),
                bytes_by_qtype=dict(bytes_by_type),
                four_bit_tensor_types=four_bit,
                has_four_bit=bool(four_bit), tensors=rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", nargs="+", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--examples", type=int, default=6)
    a = ap.parse_args()

    out = []
    for f in a.files:
        p = Path(f)
        if not p.exists():
            print(f"{f}: missing")
            continue
        inv = inventory(p)
        out.append(inv)
        print(f"\n=== {inv['file']}  ({inv['size_bytes']/2**20:.0f} MiB, "
              f"{inv['n_tensors']} tensors)")
        print(f"{'qtype':10s} {'tensors':>8s} {'MiB':>10s}")
        for qt, n in sorted(inv["by_qtype"].items(), key=lambda kv: -kv[1]):
            print(f"{qt:10s} {n:8d} {inv['bytes_by_qtype'][qt]/2**20:10.1f}")
        print(f"  contains 4-bit tensors: {'YES ' + str(inv['four_bit_tensor_types']) if inv['has_four_bit'] else 'NO'}")
        for x in inv["tensors"][: a.examples]:
            print(f"    {x['qtype']:8s} {x['name']}")

    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
        print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
