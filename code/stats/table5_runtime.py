"""Table 5: what the on-device runtime does with the same images.

Reads the records run_ondevice.py wrote and emits the LaTeX, so every number in
the table traces to a file rather than being typed in. Three columns: the runtime
at its own defaults, the runtime with its image-token floor aligned to the
framework's, and the adversarial images under that aligned setting.

The first-token latency is the wall time of a whole single-token invocation and
includes loading the model, which the table note says; it is not the latency of a
resident service.
"""
from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
RT = ROOT / "results/raw/runtime"
OUT = ROOT / "tables/table5_runtime.tex"


# Which runs were made with a bounded context window. The first three columns
# were produced before the bound was introduced and carry the runtime's own
# default, which is what makes their resident memory three times larger; the
# bound cannot change an answer here, because the prompt is about a hundred
# tokens either way.
CTX = {"adv_default.jsonl": "8192", "adv_q8_aligned.jsonl": "8192",
       "clean_q8_aligned.jsonl": "8192"}


def read(name):
    p = RT / name
    if not p.exists():
        return None
    rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    for r in rows:
        r["_ctx"] = CTX.get(name, "runtime default")
    return rows or None


def med(rows, key):
    vals = [r[key] for r in rows if r.get(key) is not None]
    return st.median(vals) if vals else None


def fmt(x, nd=0, suffix=""):
    return "---" if x is None else f"{x:.{nd}f}{suffix}"


def size_of(rows):
    s = rows[0].get("runtime_size")
    if not s:
        return "---"
    tok = (s[0] // 32) * (s[1] // 32)
    return f"${s[0]}\\times{s[1]}$ ({tok} tokens)"


def main():
    cols = [("clean,\\\\at its defaults", read("clean_default.jsonl")),
            ("clean,\\\\floor aligned", read("clean_aligned.jsonl")),
            ("clean, aligned,\\\\Q8\\_0 vision", read("clean_q8_aligned.jsonl")),
            ("adversarial,\\\\at its defaults", read("adv_default.jsonl")),
            ("adversarial,\\\\floor aligned", read("adv_aligned.jsonl")),
            ("adversarial, aligned,\\\\Q8\\_0 vision", read("adv_q8_aligned.jsonl"))]
    cols = [(n, r) for n, r in cols if r]
    if not cols:
        print("no runtime records")
        return

    # one row per setting: six settings against six short quantities fits the
    # text width, where six settings as columns did not
    def quantities(r):
        same = r[0].get("runtime_size") == r[0].get("framework_size")
        return [size_of(r),
                (f"{sum(bool(x.get('bit_identical')) for x in r)} / {len(r)}"
                 if same else "sizes differ"),
                (fmt(max((x.get("pixel_max_abs_diff") or 0) for x in r), 0)
                 if same else "---"),
                fmt(med(r, "vision_encode_ms")),
                fmt(med(r, "first_token_wall_s"), 2),
                fmt((med(r, "peak_child_rss_mb") or 0) / 1024, 1),
                fmt(sum(bool(x.get("correct")) for x in r) / len(r), 4),
                str(len(r))]

    rows = [[n.replace("\\\\", " ")] + quantities(r) for n, r in cols]
    header = ["setting", "fed to the vision tower", "bit-identical",
              "max diff", "\\makecell[r]{vision\\\\(ms)}",
              "\\makecell[r]{latency\\\\(s)}", "\\makecell[r]{memory\\\\(GB)}",
              "accuracy", "images"]
    lines = ["\\begin{table*}[!t]", "\\centering",
             "\\caption{The On-Device Runtime on the Same Images\\\\"
             "llama.cpp mtmd, CPU build, the GGUF Q4\\_K\\_M language file with the "
             "vision tower from the repository's F16 file, or from its Q8\\_0 file "
             "where the row says so. Bit-identical and max diff compare the pixels "
             "the runtime feeds its vision tower against the framework's; latency "
             "is the wall time of a whole single-token invocation and includes "
             "loading the model. The three rows with a dash were run with the "
             "context window bounded to 8192, which is also why their resident "
             "memory is a third of the others'}",
             "\\label{tab:runtime}",
             "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}l"
             + "r" * (len(header) - 1) + "@{}}", "\\toprule",
             " & ".join(header) + " \\\\", "\\midrule"]
    lines += [" & ".join(r) + " \\\\" for r in rows]
    lines += ["\\bottomrule", "\\end{tabular*}", "\\end{table*}"]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT} with {len(cols)} columns")
    for n, r in cols:
        acc = sum(bool(x.get("correct")) for x in r) / len(r)
        print(f"  {n:<22} n={len(r):<4} accuracy={acc:.4f}")


if __name__ == "__main__":
    main()
