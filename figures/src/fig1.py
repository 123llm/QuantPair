"""Figure 1 (introduction concept figure), drawn in the cartoon style of
paper-master-prompt figures_svg.md 2C: Comic font, cartoon robots, hollow block
arrows, dashed group boxes, state cards. No experimental numbers appear in it.

  python figures/src/fig1.py        # writes figures/src/fig1.svg
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from svgkit import (INK, arrow, attacker, block_arrow, check, circle, dial, face, line, lines,  # noqa: E402
                    path, photo, picture, pill, rect, researcher, robot, scale, svg, text, warning)

PHOTOS = HERE.parent / "data" / "photos"

W, H = 516, 238
YEL, BLU = "#FFD966", "#9DC3E6"                       # released model / device build (palette.md)
VIS, PROJ, LANG = "#DD8B2C", "#C05621", "#8C2F16"      # the three segments, as in Fig. 2
RED_BG, RED = "#F8D7D5", "#D9534F"
GRN_BG, GRN = "#E2F0D9", "#5CB85C"
FONT = "Comic Sans MS, Comic Neue, cursive"

b = []
# ------------------------------------------------------------------ (a), top row
b.append('<g id="panel-a">')
b.append(attacker(30, 14, 1.0))
b.append(text(30, 70, "Attacker", 7.5))
b.append(text(30, 79, "(any image)", 6.5, fill="#555555"))
b.append(block_arrow(52, 38, 32, 17))
b.append(text(68, 25, "perturb", 7))
b.append(robot(106, 8, YEL, 1.0))
b.append(text(106, 70, "Released model", 7.5))
b.append(text(106, 79, "(open weights)", 6.5, fill="#555555"))
b.append(block_arrow(127, 38, 26, 17))
# the perturbed images, the protagonist of the row
b.append(rect(158, 10, 86, 58, fill="#FFFFFF", stroke="#2F6DB5", rx=7, sw=1.8))
b.append(text(201, 22, "Perturbed images", 7.5, weight="bold"))
# three real perturbed images, as in panel (c): model A's formal run at 4/255 on the
# released weights (NIPS 2017 dev set: strawberry, monarch butterfly, pickup)
for k, name in enumerate(("A-released_0960", "A-released_0046", "A-released_0763")):
    b.append(photo(164 + k * 26.5, 29, 22, 22, PHOTOS / f"{name}.png", sw=1.0))
b.append(text(201, 62, "the same files", 6.5, fill="#555555"))
b.append(block_arrow(248, 38, 34, 17))
b.append(text(265, 25, "carried", 7))
# chest stripes = vision, projector, language; in most formats only the language
# stripe is quantized (filled), which is the reading Fig. 2 makes precise
b.append(robot(308, 8, BLU, 1.0, bands=["#FFFFFF", "#FFFFFF", LANG]))
b.append(text(308, 70, "4-bit build", 7.5))
b.append(text(308, 79, "(on the device)", 6.5, fill="#555555"))
# fan of dashed lines to three outcome cards
cards = [(RED_BG, RED, "vision path untouched:", "the image still works", False),
         (GRN_BG, GRN, "vision tower at 4 bits:", "many images stop working", True),
         (RED_BG, RED, "attack that build directly:", "it works again", False)]
for k, (bg, st, l1, l2, happy) in enumerate(cards):
    y = 6 + k * 25
    b.append(path(f"M326 40 C340 40 342 {y + 11} 356 {y + 11}", stroke="#555555", sw=0.9, dash="2.5 2"))
    b.append(rect(356, y, 154, 22, fill=bg, stroke=st, rx=6, sw=1.3))
    b.append(text(362, y + 9.5, f"#{k + 1} {l1}", 7, anchor="start"))
    b.append(text(362, y + 18.5, l2, 7, anchor="start"))
    b.append(face(499, y + 11, 6.6, happy=happy))
b.append(lines(258, 98, ["(a) A perturbation made on the released weights is carried to the 4-bit build a device runs;",
                         "whether it still works depends on which part of the model the build changes."], 7.5))
b.append('</g>')

b.append(line(8, 118, 508, 118, stroke="#B0B0B0", sw=0.9, dash="1.5 2.5"))
b.append(line(250, 124, 250, 232, stroke="#B0B0B0", sw=0.9, dash="1.5 2.5"))

# ------------------------------------------------------------------ (b), bottom left
b.append('<g id="panel-b">')
b.append(researcher(26, 132, 0.95))
b.append(text(26, 182, "Evaluator", 7.5))
b.append(block_arrow(46, 155, 26, 16))
b.append(robot(94, 128, YEL, 0.92))
b.append(text(94, 184, "released model", 7))
b.append(block_arrow(114, 155, 26, 16))
# one number on a card
b.append(rect(146, 132, 92, 46, fill="#FFFFFF", rx=7, sw=1.4))
b.append(text(192, 144, "one success rate", 7))
for k, hgt in enumerate((18, 24, 14)):
    col = "#BFBFBF" if k != 1 else "#D9534F"
    b.append(rect(170 + k * 16, 172 - hgt, 10, hgt, fill=col, rx=1, sw=0.9))
b.append(line(164, 172, 222, 172, sw=1.0))
for k, (x, lab) in enumerate(((16, "released precision only"), (130, "build not stated"))):
    b.append(warning(x, 196, 9))
    b.append(text(x + 8, 199.5, lab, 7, anchor="start"))
b.append(warning(16, 209, 9))
b.append(text(24, 212.5, "no control for an equal-size weight change", 7, anchor="start"))
b.append(text(125, 231, "(b) Robustness is measured once, on the released model.", 7.5))
b.append('</g>')

# ------------------------------------------------------------------ (c), bottom right
b.append('<g id="panel-c">')
b.append(rect(258, 128, 64, 62, fill="#E6EEF8", stroke="#2F6DB5", rx=7, sw=1.3, dash="4 2.5"))
b.append(text(290, 139, "Same images", 7.5, weight="bold"))
# four real perturbed images: model A's formal run, targeted attack at 4/255 on the
# released weights (NIPS 2017 dev set: zebra, sports car, bee, banana); copies in
# figures/data/photos, the originals' provenance in figures/data/photos/README.md
for k, name in enumerate(("A-released_0550", "A-released_0369", "A-released_0395", "A-released_0227")):
    i, j = divmod(k, 2)
    b.append(photo(264 + j * 27, 144 + i * 22, 23, 19, PHOTOS / f"{name}.png", sw=1.0))
# three arms
arms = [("carried to each build", 134), ("attacked directly", 157), ("equal-size weight noise", 180)]
for lab, y in arms:
    b.append(arrow(323, 159, 340, y, sw=1.0, size=4.5))
    b.append(rect(341, y - 9, 96, 18, fill="#FFFFFF", rx=6, sw=1.2))
    b.append(text(389, y + 2.5, lab, 7))
b.append(block_arrow(441, 158, 20, 15))
b.append(scale(486, 130, 0.95))
for k, lab in enumerate(("transfer loss", "robustness", "numerical noise")):
    b.append(pill(486, 164 + k * 13, 52, 11, lab, size=6.5))
# the dial: how much the image pathway changes
b.append(dial(276, 213, 12, frac=0.65))
b.append(text(293, 205, "the size of the change", 7, anchor="start"))
b.append(text(293, 214.5, "to the image path, "
              '<tspan font-style="italic">ρ</tspan><tspan font-size="6" dy="1.8" font-style="italic">V</tspan>',
              7, anchor="start", raw=True))
b.append(text(386, 231, "(c) Our paired protocol on every build.", 7.5))
b.append('</g>')

(HERE / "fig1.svg").write_text(svg(W, H, "Figure 1: the evaluated model and the deployed model differ", "\n".join(b), FONT),
                               encoding="utf-8")
print("wrote", HERE / "fig1.svg")
