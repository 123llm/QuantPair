"""Do two machines give the same answers on the same images?

The rule that one model's records stay on one kind of card exists because they
may not. Moving model A's formal run to the A100 is therefore conditional on
this comparison, which is reported whatever it says: byte-identical generated
text, the task-level agreement rate, and the correlation of the stored logit
probe. A disagreement here is not a reason to patch anything; it is the size of
the cross-machine floor, and it goes in the paper next to the gaps.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def read(p):
    return {json.loads(l)["item_id"]: json.loads(l)
            for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="the reference machine's records")
    ap.add_argument("--b", required=True, help="this machine's records")
    ap.add_argument("--json", default="",
                    help="also write the numbers as JSON, which is what "
                         "gate_report.py reads for gate 1")
    a = ap.parse_args()
    if not Path(a.a).exists():
        print(f"  reference records not present at {a.a}; upload them and re-run")
        return
    A, B = read(a.a), read(a.b)
    ids = sorted(set(A) & set(B))
    if not ids:
        print("  no shared items")
        return
    same_text = sum(A[i]["output_text"] == B[i]["output_text"] for i in ids)
    same_tok = sum(A[i].get("first_token_id") == B[i].get("first_token_id") for i in ids)
    both_lab = [i for i in ids if "correct" in A[i] and "correct" in B[i]]
    same_lab = sum(A[i]["correct"] == B[i]["correct"] for i in both_lab)
    corr = []
    for i in ids:
        pa, pb = A[i].get("logit_probe"), B[i].get("logit_probe")
        if pa and pb and len(pa) == len(pb):
            corr.append(float(np.corrcoef(pa, pb)[0, 1]))
    print(f"  items compared              {len(ids)}")
    print(f"  identical generated text    {same_text}/{len(ids)} "
          f"({same_text/len(ids):.4f})")
    print(f"  identical first token       {same_tok}/{len(ids)}")
    if both_lab:
        print(f"  same task-level label       {same_lab}/{len(both_lab)} "
              f"({same_lab/len(both_lab):.4f})")
    if corr:
        print(f"  logit-probe correlation     median {np.median(corr):.6f}, "
              f"min {min(corr):.6f}")
    if a.json:
        import json as _json
        Path(a.json).write_text(_json.dumps(dict(
            a=a.a, b=a.b, n=len(ids),
            identical_text=same_text, identical_first_token=same_tok,
            task_agreement=(same_lab / len(both_lab)) if both_lab else None,
            logit_corr_median=(float(np.median(corr)) if corr else None),
            logit_corr_min=(float(min(corr)) if corr else None),
        ), indent=1), encoding="utf-8")
        print(f"  wrote {a.json}")
    print("  verdict: " + ("the two machines agree on every item"
                           if same_text == len(ids) else
                           f"they differ on {len(ids)-same_text} item(s); that "
                           "difference is the cross-machine floor and is reported"))


if __name__ == "__main__":
    main()
