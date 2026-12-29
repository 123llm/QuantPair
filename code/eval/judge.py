"""The third success criterion: does the output mean the target sentence?

The protocol fixes three criteria for a targeted attack (docs/protocol.md 5):
exact string match, containing a distinctive phrase, and semantic equivalence.
The first two are computed inside run_version.py; this module adds the third.

The judge is a fixed open-weight text-similarity model with a threshold frozen on
the calibration split. No commercial interface is used, and the threshold is never
retuned after the formal run starts. Judge agreement with human reading is
reported from the researcher's 200-item check, as the protocol requires.

Why a similarity model rather than a prompted model as judge: the question here is
narrow and symmetric -- do two short sentences say the same thing -- and a fixed
embedding plus a frozen threshold is reproducible from the weights alone, with no
prompt to drift.

Usage:
  python judge.py calibrate --records cal.jsonl --out thresh.json
  python judge.py score --records recs.jsonl --threshold thresh.json --out scored.jsonl
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

DEFAULT_MODEL = "/opt/quantpair/models/openai__clip-vit-large-patch14"


class TextScorer:
    """Cosine similarity between two short texts, from a fixed open encoder."""

    def __init__(self, model_dir: str, device: str = "cuda"):
        from transformers import AutoModel, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModel.from_pretrained(model_dir).to(device).eval()
        self.device = device
        self.model_dir = model_dir

    @torch.no_grad()
    def embed(self, texts: list[str]) -> torch.Tensor:
        enc = self.tok(texts, padding=True, truncation=True, max_length=77,
                       return_tensors="pt").to(self.device)
        v = None
        if hasattr(self.model, "get_text_features"):
            v = self.model.get_text_features(**enc)
        if not isinstance(v, torch.Tensor):
            # depending on the version this returns the model output object rather
            # than the pooled features, so unwrap it instead of assuming
            out = v if v is not None else self.model(**enc)
            for attr in ("text_embeds", "pooler_output"):
                cand = getattr(out, attr, None)
                if isinstance(cand, torch.Tensor):
                    v = cand
                    break
            else:
                h = out.last_hidden_state
                mask = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
                v = (h * mask).sum(1) / mask.sum(1).clamp_min(1e-6)
        return torch.nn.functional.normalize(v.float(), dim=-1)

    def similarity(self, a: list[str], b: list[str]) -> list[float]:
        ea, eb = self.embed(a), self.embed(b)
        return (ea * eb).sum(-1).tolist()


def read(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines()
            if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["calibrate", "score"])
    ap.add_argument("--records", required=True,
                    help="JSONL with output_text and target (from run_version.py)")
    ap.add_argument("--manifest", default="",
                    help="join the target text from this manifest when the records "
                         "predate it being stored")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--threshold", default="", help="score mode: the frozen threshold file")
    ap.add_argument("--human", default="",
                    help="calibrate mode: labelled records from judge_sheet.py. "
                         "The formal threshold is fitted to these, not to the "
                         "'contains a phrase' criterion, which would make this "
                         "criterion agree with that one by construction "
                         "(docs/decisions.md 36)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    rows = read(a.records)
    if a.manifest:
        tgt = {m["item_id"]: m.get("target") for m in read(a.manifest)}
        for r in rows:
            r.setdefault("target", tgt.get(r["item_id"]))
    rows = [r for r in rows if r.get("target")]
    if not rows:
        raise SystemExit("no records carry a target; pass --manifest to join it in")
    sc = TextScorer(a.model, a.device)
    sims = []
    B = 64
    for i in range(0, len(rows), B):
        chunk = rows[i:i + B]
        sims += sc.similarity([r["output_text"] for r in chunk],
                              [r["target"] for r in chunk])
    for r, s in zip(rows, sims):
        r["judge_similarity"] = round(float(s), 6)

    if a.mode == "calibrate" and a.human:
        lab = {(r["item_id"], r.get("variant")): r["human_same_meaning"]
               for r in read(a.human)}
        keyed = [(lab.get((r["item_id"], r.get("variant"))), r["judge_similarity"])
                 for r in rows]
        pos = sorted(sim for l, sim in keyed if l == 1)
        neg = sorted(sim for l, sim in keyed if l == 0)
        if not pos or not neg:
            raise SystemExit("the human labels cover only one class "
                             f"(positives={len(pos)} negatives={len(neg)}); "
                             "the sheet needs both")
        lo = pos[max(0, int(0.05 * len(pos)) - 1)]
        hi = neg[int(0.95 * len(neg))] if len(neg) > 1 else neg[0]
        thr = (lo + hi) / 2
        agree = sum(int((sim >= thr) == bool(l)) for l, sim in keyed if l is not None)
        n = sum(1 for l, _ in keyed if l is not None)
        out = dict(model=a.model, threshold=round(float(thr), 6), fitted_to="human labels",
                   n_positive=len(pos), n_negative=len(neg),
                   positive_p05=round(float(lo), 6), negative_p95=round(float(hi), 6),
                   separated=bool(lo > hi),
                   agreement_with_human=round(agree / n, 4) if n else None,
                   note=("the classes separate, so the threshold is the midpoint"
                         if lo > hi else
                         "the classes OVERLAP: this criterion cannot be trusted as set"))
        Path(a.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
        print(json.dumps(out, indent=1))
        return

    if a.mode == "calibrate":
        # The threshold separates "the output is the target" from "it is not".
        # On the calibration split the exact-match records are positives and the
        # rest are negatives; the threshold is the midpoint between the classes,
        # and the separation is reported so a poor one is visible.
        pos = [r["judge_similarity"] for r in rows if r.get("target_exact")]
        neg = [r["judge_similarity"] for r in rows if not r.get("target_exact")]
        if not pos:
            pos = [r["judge_similarity"] for r in rows if r.get("target_contains")]
            neg = [r["judge_similarity"] for r in rows if not r.get("target_contains")]
        if not pos or not neg:
            raise SystemExit("the calibration records have only one class; "
                             "cannot set a threshold (positives=%d negatives=%d)"
                             % (len(pos), len(neg)))
        pos.sort(); neg.sort()
        lo, hi = pos[max(0, int(0.05 * len(pos)) - 1)], neg[int(0.95 * len(neg))]
        thr = (lo + hi) / 2
        out = dict(model=a.model, threshold=round(float(thr), 6),
                   n_positive=len(pos), n_negative=len(neg),
                   positive_p05=round(float(lo), 6), negative_p95=round(float(hi), 6),
                   separated=bool(lo > hi),
                   note=("the classes separate, so the threshold is the midpoint"
                         if lo > hi else
                         "the classes OVERLAP: this criterion cannot be trusted as set"))
        Path(a.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
        print(json.dumps(out, indent=1))
        return

    th = json.loads(Path(a.threshold).read_text(encoding="utf-8"))["threshold"]
    for r in rows:
        r["target_semantic"] = int(r["judge_similarity"] >= th)
    Path(a.out).write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    n = len(rows)
    print(f"scored {n} records at threshold {th:.6f}: "
          f"semantic={sum(r['target_semantic'] for r in rows)/n:.4f}  "
          f"contains={sum(r.get('target_contains', 0) for r in rows)/n:.4f}  "
          f"exact={sum(r.get('target_exact', 0) for r in rows)/n:.4f}")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
