"""Figure 2: overview of the method (paper-master-prompt figures_svg.md 2A).

Two stage panels side by side, numbered steps (1)-(9), a formula or a small chart
in every sub-panel and a legend strip underneath. Step 1 carries the per-tensor
facts of Table I (which segment each published format quantizes); Step 2 is the
paired protocol of Section IV. The earlier version of this figure, the coverage
chart alone, is in git history (commit 108c2cc).

  python figures/src/fig2.py        # writes figures/src/fig2.svg
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from svgkit import (INK, arrow, circle, elbow, line, path, photo, picture, pill, rect, robot,  # noqa: E402
                    svg, text)

# real images (figures/data/photos/README.md): one source image of the NIPS 2017 dev
# set (a rainbow lorikeet), perturbed on model B's released weights (steps 4 and 5: the
# same file is carried) and by the direct attack on the NF4 vision-only build (step 6)
PHOTOS = HERE.parent / "data" / "photos"

W, H = 516, 300
FONT = "Times New Roman, Times, serif"
VIS, PROJ, LANG = "#DD8B2C", "#C05621", "#8C2F16"
YEL, BLU = "#FFD966", "#9DC3E6"
S1_BG, S1_ED = "#F8DDE3", "#B07A86"
S2_BG, S2_ED = "#DCE3F3", "#7F8FB8"
SUB1, SUB2, SUB3 = "#FDF0E4", "#EAF4E8", "#E7F3F6"
GRAD, FLOW = "#C00000", "#3B6BC6"

# Which segment each format quantizes, as the per-tensor check establishes on every
# run (code/builds/per_tensor_check.py asserts it; Table I): (vision, projector, language)
COVERAGE = [("NF4 (bitsandbytes default)", (1, 1, 1)),
            ("NF4, language only (built here)", (0, 0, 1)),
            ("AWQ", (0, 0, 1)), ("GPTQ", (0, 0, 1)), ("GGUF Q4_K_M", (0, 0, 1))]


def num(cx, cy, k):
    """Circled step number."""
    return circle(cx, cy, 5.4, fill="#FFFFFF", sw=0.9) + text(cx, cy + 2.6, str(k), 7.5)


def sub(x, y, w, h, fill, k, title):
    return (rect(x, y, w, h, fill=fill, stroke="#9A9A9A", rx=3, sw=0.7) + num(x + 8.5, y + 9, k) +
            text(x + 17, y + 11.6, title, 8, anchor="start", weight="bold"))


def eq(x, y, raw, size=7.5, anchor="start"):
    return text(x, y, raw, size, anchor=anchor, raw=True)


def it(s):
    return f'<tspan font-style="italic">{s}</tspan>'


def low(s, size=6):
    return f'<tspan font-size="{size}" dy="1.8">{s}</tspan><tspan dy="-1.8">​</tspan>'


def high(s, size=6):
    return f'<tspan font-size="{size}" dy="-3">{s}</tspan><tspan dy="3">​</tspan>'


def seg(x, y, w, h, q, col):
    if q:
        return rect(x, y, w, h, fill=col, stroke=INK, rx=1.3, sw=0.7)
    return rect(x, y, w, h, fill="#FFFFFF", stroke="#808080", rx=1.3, sw=0.7) + \
        text(x + w / 2, y + h * 0.8, "=", 6.5, fill="#606060")


b = []
# =============================================================== stage panels
b.append(rect(4, 4, 200, 258, fill=S1_BG, stroke=S1_ED, rx=5, sw=1.0, dash="4 2.5"))
b.append(text(104, 23, "Step 1: What each build changes", 12.5, weight="bold", style="italic"))
b.append(rect(210, 4, 302, 258, fill=S2_BG, stroke=S2_ED, rx=5, sw=1.0, dash="4 2.5"))
b.append(text(361, 23, "Step 2: Paired evaluation and tests", 12.5, weight="bold", style="italic"))

# ------------------------------------------------ (1) per-tensor coverage matrix
b.append('<g id="panel-1">')
b.append(sub(10, 30, 188, 100, SUB1, 1, "Per-tensor check against the release"))
cols = [("vision", 134), ("proj.", 156), ("language", 181)]
for lab, x in cols:
    b.append(text(x, 52, lab, 6.5))
for k, (lab, q) in enumerate(COVERAGE):
    y = 57 + k * 12.5
    b.append(text(15, y + 7.3, lab, 7, anchor="start"))
    for (cl, x), qq, col in zip(cols, q, (VIS, PROJ, LANG)):
        b.append(seg(x - 6, y, 12, 9, qq, col))
b.append(text(104, 124, "dequantize, then compare every tensor", 6.5, fill="#444444", style="italic"))
b.append('</g>')

# ------------------------------------------------ (2) one quantizer, three skip lists
b.append('<g id="panel-2">')
b.append(sub(10, 136, 188, 62, SUB2, 2, "One quantizer, three skip lists"))
for k, (lab, q) in enumerate((("vision only", (1, 1, 0)), ("language only", (0, 0, 1)), ("both", (1, 1, 1)))):
    x = 44 + k * 60
    for j, col in enumerate((VIS, PROJ, LANG)):
        b.append(seg(x - 12, 152 + j * 9.5, 24, 7.5, q[j], col))
    b.append(text(x, 192, lab, 7))
b.append('</g>')

# ------------------------------------------------ (3) rho_V
b.append('<g id="panel-3">')
b.append(sub(10, 204, 188, 52, SUB3, 3, "How much the image pathway changes"))
L = it("ℓ")
b.append(eq(104, 230, f"{it('ρ')}{low('V', 6.5)} = (∑{low(L)}‖{it('W')}′{low(L)} − {it('W')}{low(L)}‖{high('2')}"
                      f" / ∑{low(L)}‖{it('W')}{low(L)}‖{high('2')}){high('1/2')}", 8, anchor="middle"))
b.append(text(104, 248, "over the 104 vision linear weights; position table excluded", 6.5, fill="#444444",
              style="italic"))
b.append('</g>')

# ------------------------------------------------ (4) attack on the released weights
b.append('<g id="panel-4">')
b.append(sub(216, 30, 104, 100, SUB1, 4, "Attack the release"))
b.append(robot(240, 47, YEL, 0.72))
b.append(photo(280, 52, 30, 24, PHOTOS / "B-released_0004.png"))
b.append(arrow(254, 66, 278, 64, sw=0.9, size=4))
b.append(elbow([(295, 78), (295, 89), (240, 89), (240, 86)], stroke=GRAD, sw=0.9, dash="2.5 1.8", size=4))
b.append(text(268, 98, "gradient", 6.5, fill=GRAD))
b.append(eq(268, 112, f"{it('x')}{low(it('t') + '+1')} = Π({it('x')}{low(it('t'))} ∓ {it('α')} sign ∇{it('L')})", 7.2,
            anchor="middle"))
b.append(eq(268, 123, f"{it('ε')} = 4/255, 200 steps", 7, anchor="middle"))
b.append('</g>')

# ------------------------------------------------ (5) carried to every build
b.append('<g id="panel-5">')
b.append(sub(324, 30, 92, 100, SUB1, 5, "Carry to builds"))
b.append(photo(330, 50, 22, 18, PHOTOS / "B-released_0004.png"))
b.append(arrow(353, 59, 359, 59, sw=0.9, size=3.5))
for k in range(3):
    q = (k == 2)
    b.append(robot(370 + k * 15, 46, BLU, 0.4, bands=[[ "#FFFFFF", VIS][q], ["#FFFFFF", PROJ][q], LANG]))
base = 116
b.append(line(334, base, 406, base, sw=0.8))
for k, hgt in enumerate((30, 29, 16)):
    b.append(rect(340 + k * 22, base - hgt, 13, hgt, fill="#6F9BC8" if k == 0 else "#E9A266", stroke=INK,
                  rx=0.8, sw=0.6))
b.append(line(394, base - 30, 394, base - 16, sw=0.7))
b.append(line(391, base - 30, 397, base - 30, sw=0.7))
b.append(line(391, base - 16, 397, base - 16, sw=0.7))
b.append(eq(400, base - 20, it("G"), 7.5))
b.append(text(346.5, base + 8, "release", 6.2, fill="#444444"))
b.append(text(379.5, base + 8, "builds", 6.2, fill="#444444"))
b.append('</g>')

# ------------------------------------------------ (6) direct attack
b.append('<g id="panel-6">')
b.append(sub(420, 30, 86, 100, SUB1, 6, "Attack each build"))
b.append(robot(444, 47, BLU, 0.72, bands=[VIS, PROJ, LANG]))
b.append(photo(468, 52, 30, 24, PHOTOS / "B-nf4vis_0004.png"))
b.append(arrow(458, 66, 466, 65, sw=0.9, size=4))
b.append(elbow([(483, 78), (483, 89), (444, 89), (444, 86)], stroke=GRAD, sw=0.9, dash="2.5 1.8", size=4))
b.append(eq(463, 105, f"ASR{low('dir')}({it('b')}) − ASR{low('dir')}(FP)", 7.2, anchor="middle"))
b.append(text(463, 116, "near zero: a transfer", 6.5, fill="#444444", style="italic"))
b.append(text(463, 124.5, "loss, not robustness", 6.5, fill="#444444", style="italic"))
b.append('</g>')

# ------------------------------------------------ (7) weight-space controls
b.append('<g id="panel-7">')
b.append(sub(216, 136, 104, 76, SUB2, 7, "Weight-space controls"))
b.append(eq(268, 160, f"{it('r')} = {it('W')}{low('NF4')} − {it('W')}{low('release')}", 7.5, anchor="middle"))
for k, lab in enumerate(("noise", "permute", "negate")):
    x = 236 + k * 32
    b.append(arrow(268, 165, x, 177, sw=0.7, size=3.5))
    b.append(pill(x, 184, 29, 11, lab, size=6.5))
b.append(text(268, 204, "same size, other structure", 6.5, fill="#444444", style="italic"))
b.append('</g>')

# ------------------------------------------------ (8) dose ladder
b.append('<g id="panel-8">')
b.append(sub(324, 136, 92, 76, SUB2, 8, "Dose ladder"))
x0, y0, x1, y1 = 340, 196, 408, 152
b.append(line(x0, y0, x1, y0, sw=0.7))
b.append(line(x0, y0, x0, y1, sw=0.7))
pts = [(0.05, 0.0), (0.25, 0.08), (0.45, 0.25), (0.65, 0.6), (0.85, 0.85)]
b.append(path("M" + " L".join(f"{x0 + (x1 - x0) * u:.1f} {y0 - (y0 - y1) * v:.1f}" for u, v in pts),
              stroke="#1F5FA0", sw=1.0))
for u, v in pts:
    b.append(circle(x0 + (x1 - x0) * u, y0 - (y0 - y1) * v, 1.8, fill="#1F5FA0", stroke="#FFFFFF", sw=0.5))
b.append(path(f"M{x0 + (x1 - x0) * 0.6:.1f} {y0 - (y0 - y1) * 0.58 - 3:.1f} l3 3 l-3 3 l-3 -3 Z",
              fill="#D55E00", stroke="#FFFFFF", sw=0.5))
b.append(eq((x0 + x1) / 2, y0 + 10, f"{it('ρ')}{low('V')}", 7, anchor="middle"))
b.append(eq(x0 - 4, (y0 + y1) / 2 + 2, it("G"), 7, anchor="end"))
b.append('</g>')

# ------------------------------------------------ (9) attacker variants
b.append('<g id="panel-9">')
b.append(sub(420, 136, 86, 76, SUB2, 9, "Vary the attacker"))
for k, lab in enumerate(("steps, start, budget", "surrogate encoders", "two-model ensemble")):
    b.append(pill(463, 162 + k * 15, 78, 11.5, lab, size=6.5))
b.append('</g>')

# ------------------------------------------------ safeguards strip and flows
b.append(rect(216, 218, 290, 38, fill="#FFFFFF", stroke="#9A9A9A", rx=3, sw=0.7))
b.append(text(222, 230, "Statistics:", 7.5, anchor="start", weight="bold"))
b.append(text(259, 230, "the same images on every build; one bootstrap over images, shared", 7, anchor="start"))
b.append(text(222, 241, "by every quantity; exact McNemar tests with a Holm adjustment; clean images", 7, anchor="start"))
b.append(text(222, 252, "pass through the same 8-bit file round trip as perturbed ones", 7, anchor="start"))
b.append(arrow(320, 66, 327, 66, sw=1.0, size=4))       # (4) -> (5)
b.append(arrow(416, 66, 423, 66, sw=1.0, size=4))       # (5) -> (6)
# the builds of Step 1 are the targets of Step 2
b.append(elbow([(198, 66), (207, 66), (207, 28.5), (370, 28.5), (370, 34)], stroke=FLOW, sw=0.9, dash="3 2", size=4))
b.append(elbow([(370, 130), (370, 139)], stroke=FLOW, sw=0.9, dash="3 2", size=4))

# =============================================================== legend strip
b.append(rect(4, 268, 508, 28, fill="#FFFFFF", stroke="#7F7F7F", rx=4, sw=0.8, dash="3 2"))
lx = 14
b.append(robot(lx, 270, YEL, 0.36))
b.append(text(lx + 9, 285, "released model", 7, anchor="start"))
lx += 62
b.append(robot(lx, 270, BLU, 0.36))
b.append(text(lx + 9, 285, "4-bit build", 7, anchor="start"))
lx += 46
b.append(picture(lx, 275, 14, 12, seed=0))
b.append(text(lx + 17, 285, "perturbed image", 7, anchor="start"))
lx += 68
for col, lab, wd in ((VIS, "vision", 20), (PROJ, "projector", 29), (LANG, "language", 28)):
    b.append(rect(lx, 277, 10, 8, fill=col, stroke=INK, rx=1.2, sw=0.6))
    b.append(text(lx + 12, 284.5, lab, 7, anchor="start"))
    lx += 12 + wd
b.append(text(lx, 284.5, "quantized", 7, anchor="start"))
lx += 36
b.append(seg(lx, 277, 10, 8, 0, None))
b.append(text(lx + 12, 284.5, "bit-identical", 7, anchor="start"))
lx += 50
b.append(line(lx, 281, lx + 12, 281, stroke=GRAD, sw=0.9, dash="2.5 1.8"))
b.append(text(lx + 14, 284.5, "gradient", 7, anchor="start"))
lx += 46
b.append(line(lx, 281, lx + 12, 281, stroke=FLOW, sw=0.9, dash="3 2"))
b.append(text(lx + 14, 284.5, "builds, images", 7, anchor="start"))

(HERE / "fig2.svg").write_text(svg(W, H, "Figure 2: overview of the method", "\n".join(b), FONT), encoding="utf-8")
print("wrote", HERE / "fig2.svg")
