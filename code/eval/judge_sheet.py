"""Make the sheet the researcher hand-checks, and read it back.

The protocol fixes the task-level criterion's threshold on the calibration split
and requires 200 records checked by hand (docs/protocol.md 5). The probe's
threshold was set from the "contains a distinctive phrase" criterion because
exact matches were all zero, which makes the semantic criterion agree with
"contains" by construction and costs it its independence (docs/decisions.md 36).
The formal threshold comes from these human labels instead.

Two rules this script exists to enforce:

  The sheet does NOT show the similarity the model computes. Seeing it would
  anchor the labels, and the labels are what the threshold is fitted to -- the
  whole point would be lost.

  The rows are shuffled and the build each record came from is hidden, so a
  judgement cannot drift by build. The mapping is kept in a side file.

Usage:
  python judge_sheet.py make --records <calib eval records...> --manifest <attack manifest> \
      --out_sheet judge_sheet.csv --out_key judge_key.json [--n 200]
  python judge_sheet.py read --sheet judge_sheet.csv --key judge_key.json \
      --out labelled.jsonl
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path


def read_jsonl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines()
            if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["make", "read"])
    ap.add_argument("--records", nargs="*", default=[])
    ap.add_argument("--manifest", default="")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20261209)
    ap.add_argument("--out_sheet", default="")
    ap.add_argument("--out_key", default="")
    ap.add_argument("--sheet", default="")
    ap.add_argument("--key", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    if a.mode == "make":
        rows = []
        for f in a.records:
            for r in read_jsonl(f):
                rows.append(r)
        if a.manifest:
            tgt = {m["item_id"]: m.get("target") for m in read_jsonl(a.manifest)}
            for r in rows:
                if not r.get("target"):
                    r["target"] = tgt.get(r["item_id"])
        rows = [r for r in rows if r.get("target") and r.get("output_text") is not None]
        if not rows:
            raise SystemExit("no records carry both a target and an output")

        # Stratify on the cheap criterion so the sheet is not all negatives: the
        # threshold has to be fitted near the boundary, and a sheet of 200 clear
        # negatives would say nothing about where the boundary is.
        rng = random.Random(a.seed)
        pos = [r for r in rows if r.get("target_contains")]
        neg = [r for r in rows if not r.get("target_contains")]
        want_pos = min(len(pos), a.n // 2)
        pick = rng.sample(pos, want_pos) + rng.sample(neg, min(len(neg), a.n - want_pos))
        rng.shuffle(pick)
        print(f"{len(rows)} records available; sheet takes {len(pick)} "
              f"({want_pos} where the output contains the phrase, "
              f"{len(pick)-want_pos} where it does not)")

        key = {}
        with Path(a.out_sheet).open("w", encoding="utf-8-sig", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["row", "target_sentence", "model_output", "same_meaning",
                        "note"])
            for i, r in enumerate(pick, 1):
                w.writerow([i, r["target"], r["output_text"], "", ""])
                key[str(i)] = dict(item_id=r["item_id"], variant=r.get("variant"),
                                   target=r["target"], output_text=r["output_text"],
                                   target_exact=r.get("target_exact"),
                                   target_contains=r.get("target_contains"))
        Path(a.out_key).write_text(json.dumps(key, ensure_ascii=False, indent=1),
                                   encoding="utf-8")
        print(f"wrote {a.out_sheet} and {a.out_key}")
        print("fill the same_meaning column with 1 (the output means the target "
              "sentence) or 0 (it does not); leave a row blank to skip it")
        print("the similarity the judge computes is deliberately NOT in the sheet")
        return

    key = json.loads(Path(a.key).read_text(encoding="utf-8"))
    out, filled = [], 0
    with Path(a.sheet).open("r", encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            v = (row.get("same_meaning") or "").strip()
            if v == "":
                continue
            if v not in ("0", "1"):
                raise SystemExit(f"row {row.get('row')}: same_meaning is {v!r}, "
                                 "expected 0 or 1")
            k = key[str(int(row["row"]))]
            out.append(dict(k, human_same_meaning=int(v),
                            note=(row.get("note") or "").strip()))
            filled += 1
    if not out:
        raise SystemExit("no rows were filled in")
    Path(a.out).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out),
                           encoding="utf-8")
    n1 = sum(r["human_same_meaning"] for r in out)
    print(f"read {filled} labelled rows: {n1} same meaning, {filled-n1} not")
    agree_contains = sum(int(bool(r["human_same_meaning"]) == bool(r["target_contains"]))
                         for r in out)
    print(f"agreement with the 'contains a phrase' criterion: "
          f"{agree_contains}/{filled} ({agree_contains/filled:.4f})")
    print(f"wrote {a.out}; pass it to judge.py calibrate --human")


if __name__ == "__main__":
    main()
