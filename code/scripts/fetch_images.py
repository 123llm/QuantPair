"""Fetch the clean images of the NIPS 2017 adversarial-competition dev set and
build the closed-form manifest used by code/eval/run_version.py.

Only `clean/` and `cases.json` are taken from the mirror repository: the repo's
other directories carry different, partly non-redistributable licences
(docs/data_report.md). Every record keeps the per-image author and source URL so
the attribution table required by CC BY 2.0 can be produced.

The question is four-way multiple choice built from the original ImageNet label:
the correct option is the image's own label, the three distractors are drawn from
the labels present in the same file, excluding any label that shares a word with
the correct one (a documented rule, seeded, so the manifest is reproducible).

Usage:
  python fetch_images.py --out_dir <dir> [--repo ...] [--seed 20261207]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
from pathlib import Path

WORD = re.compile(r"[a-z]+")


def words(label: str) -> set[str]:
    return set(WORD.findall(label.lower()))


def pick_distractors(true_label: str, pool: list[str], rng: random.Random, k: int = 3):
    tw = words(true_label)
    ok = [l for l in pool if l != true_label and not (words(l) & tw)]
    if len(ok) < k:
        return None
    return rng.sample(ok, k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="yifeiz29/NIPS2017-AdvSuite")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--seed", type=int, default=20261207)
    ap.add_argument("--n_calib", type=int, default=100)
    ap.add_argument("--n_probe", type=int, default=300)
    ap.add_argument("--endpoint", default="https://hf-mirror.com")
    a = ap.parse_args()

    os.environ["HF_ENDPOINT"] = a.endpoint
    from huggingface_hub import snapshot_download

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    local = snapshot_download(repo_id=a.repo, repo_type="dataset",
                              local_dir=str(out / "raw"),
                              allow_patterns=["clean/*", "cases.json", "LICENSE*", "README*"],
                              max_workers=4)
    local = Path(local)
    print("fetched to", local)

    cases = json.loads((local / "cases.json").read_text(encoding="utf-8"))
    if isinstance(cases, dict):
        cases = cases.get("cases") or list(cases.values())
    print(f"cases.json: {len(cases)} records")

    # ---- licence audit: every record must assert CC BY 2.0 with an author
    lic, no_author = {}, 0
    for c in cases:
        src = c.get("source", {})
        lic[str(src.get("license"))] = lic.get(str(src.get("license")), 0) + 1
        if not src.get("author"):
            no_author += 1
    print("licences:", lic, "| records without an author:", no_author)

    labels = sorted({c["source"]["imagenet_label"] for c in cases
                     if c.get("source", {}).get("imagenet_label")})
    print(f"distinct labels: {len(labels)}")

    rng = random.Random(a.seed)
    items, attrib, reasons = [], [], {}

    def skip(why):
        reasons[why] = reasons.get(why, 0) + 1

    for c in sorted(cases, key=lambda r: str(r.get("id"))):
        src = c.get("source", {})
        label = src.get("imagenet_label")
        rec_id = c.get("id")
        if not label or not rec_id:
            skip("no label or id")
            continue
        # `image` is a repo-relative path with a prefix; the file sits in clean/
        # under the record id, not under the original image_id.
        path = local / "clean" / Path(str(c.get("image", ""))).name
        if not path.exists():
            path = local / "clean" / f"{rec_id}.png"
        if not path.exists():
            skip("image file not found")
            continue
        d = pick_distractors(label, labels, rng)
        if d is None:
            skip("too few usable distractors")
            continue
        opts = [label] + d
        rng.shuffle(opts)
        answer = chr(ord("A") + opts.index(label))
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        items.append(dict(item_id=str(rec_id), image=str(path),
                          prompt="Which of these best describes the main object in the image?",
                          choices=opts, answer=answer,
                          image_sha256=sha, true_label=label,
                          source_image_id=src.get("image_id")))
        attrib.append(dict(item_id=str(rec_id), source_image_id=src.get("image_id"),
                           author=src.get("author"), source_url=src.get("url"),
                           license=src.get("license")))
    print(f"manifest items: {len(items)} | skipped: {reasons or 'none'}")
    if not items:
        raise SystemExit("no manifest items were built; check the field names in cases.json")

    (out / "manifest_full.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in items), encoding="utf-8")
    (out / "attribution.json").write_text(json.dumps(attrib, indent=1, ensure_ascii=False),
                                          encoding="utf-8")

    # ---- disjoint splits, in manifest order after a seeded shuffle.
    # The shuffle is seeded, so calib and probe keep exactly the items they had
    # when the probe ran; only the size of `main` changed (500 -> 600, after the
    # probe showed the equivalence test needs more items; docs/protocol.md
    # append record of 2026-12-08).
    rng2 = random.Random(a.seed + 1)
    order = items[:]
    rng2.shuffle(order)
    n_cal, n_probe = a.n_calib, a.n_probe
    splits = dict(calib=order[:n_cal],
                  probe=order[n_cal:n_cal + n_probe],
                  main=order[n_cal + n_probe:])
    for name, rows in splits.items():
        (out / f"manifest_{name}.jsonl").write_text(
            "\n".join(json.dumps(x, ensure_ascii=False) for x in rows), encoding="utf-8")
        print(f"  {name}: {len(rows)}")
    ids = [set(r["item_id"] for r in rows) for rows in splits.values()]
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2]), "splits overlap"
    print("splits are disjoint")


if __name__ == "__main__":
    main()
