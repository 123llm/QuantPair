"""Method small figure (paper-master-prompt figures_svg.md 2D): how the whole paired
measurement is wired -- which steps, in what order, where the branches split and
merge, and what comes out. Block names are those of the method overview (Fig. 3)
and of Algorithm 1. Visual language of method_module_ref.png: one light apricot
dashed frame, rounded process blocks with light fills and darker edges of the same
hue, pill-shaped outputs, a one-line italic footnote, no legend strip.

  python figures/src/fig_flow.py        # writes figures/src/fig_flow.svg
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from svgkit import INK, arrow, elbow, line, photo, rect, svg, text  # noqa: E402

PHOTOS = HERE.parent / "data" / "photos"
W, H = 252, 192
FONT = "Times New Roman, Times, serif"
GRN = ("#E2F0D9", "#70AD47")      # checks
BLU = ("#DDEBF7", "#5B9BD5")      # builds
ORG = ("#FBE5D6", "#ED7D31")      # attacks (perturbation = orange-red family, as in Fig. 3)
YEL = ("#FFF2CC", "#BF9000")      # evaluation
PUR = ("#E4DFEC", "#8064A2")      # statistics
GRY = ("#F2F2F2", "#7F7F7F")      # file round trip
FLOW = "#3B6BC6"                  # builds / images carried on (blue dashed, as in Fig. 3)


def block(x, y, w, h, c, name, sub=None, size=7.5):
    out = rect(x, y, w, h, fill=c[0], stroke=c[1], rx=3, sw=0.9)
    if sub is None:
        out += text(x + w / 2, y + h / 2 + 0.35 * size, name, size, raw=True)
    else:
        out += text(x + w / 2, y + h / 2 - 1.2, name, size, raw=True)
        out += text(x + w / 2, y + h / 2 + 7.0, sub, 6.2, fill="#444444", raw=True)
    return out


def it(s):
    return f'<tspan font-style="italic">{s}</tspan>'


def low(s, size=6):
    return f'<tspan font-size="{size}" dy="1.6">{s}</tspan><tspan dy="-1.6">​</tspan>'


b = []
b.append(rect(3, 3, W - 6, H - 6, fill="#FDF3E7", stroke="#7F7F7F", rx=6, sw=0.9, dash="4 2.5"))
b.append(text(W / 2, 17, "Paired Cross-Build Measurement", 10, weight="bold", style="italic"))

# ------------------------------------------------ row 1: every build through the per-tensor check
b.append('<g id="builds">')
for k, (lab, c) in enumerate((("Published builds", BLU), ("Weight-space controls", BLU), ("Dose ladder", BLU))):
    b.append(block(10, 25 + k * 13, 74, 11, c, lab, size=6.8))
    b.append(line(84, 30.5 + k * 13, 89, 30.5 + k * 13, sw=0.8))
b.append(line(89, 30.5, 89, 56.5, sw=0.8))                      # merge point of the three sources
b.append(arrow(89, 43.5, 98, 43.5, sw=0.8, size=4))
b.append(block(98, 31, 70, 25, GRN, "Per-tensor check", "dequantize, compare"))
b.append(arrow(168, 43.5, 178, 43.5, sw=0.8, size=4))
b.append(block(178, 31, 64, 25, BLU, f"Builds {it('b')}", None))
b.append(text(210, 52.5, f"{it('ρ')}{low('V')} per build", 6.2, fill="#444444", raw=True))
b.append('</g>')

# ------------------------------------------------ row 2: the same images, two attacks, one round trip
b.append('<g id="attacks">')
b.append(photo(10, 79, 26, 24, PHOTOS / "clean_0004.png", sw=0.9))
b.append(text(23, 112, f"{it('x')}{low('0')}, 600 images", 6.2, fill="#444444", raw=True))
b.append(line(36, 91, 41, 91, sw=0.8))
b.append(line(41, 76, 41, 106, sw=0.8))                          # split to the two attacks
b.append(arrow(41, 76, 48, 76, sw=0.8, size=4))
b.append(arrow(41, 106, 48, 106, sw=0.8, size=4))
b.append(block(48, 65, 72, 22, ORG, "Attack each build", f"200 steps on {it('b')}"))
b.append(block(48, 95, 72, 22, ORG, "Attack the release", f"200 steps, {it('ε')} = 4/255"))
# builds feed the direct attack and the evaluation (blue dashed)
b.append(elbow([(190, 56), (190, 60.5), (104, 60.5), (104, 65)], stroke=FLOW, sw=0.8, dash="3 2", size=4))
b.append(arrow(226, 56, 226, 72, stroke=FLOW, sw=0.8, dash="3 2", size=4))
b.append(elbow([(120, 76), (126, 76), (126, 86), (131, 86)], sw=0.8, size=4))
b.append(elbow([(120, 106), (126, 106), (126, 96), (131, 96)], sw=0.8, size=4))
b.append(text(123, 71.5, "direct", 6, style="italic", fill="#444444"))
b.append(text(123, 115.5, "carry", 6, style="italic", fill="#444444"))
b.append(block(131, 79, 48, 24, GRY, "8-bit file", "write, read back"))
b.append(arrow(179, 91, 190, 91, sw=0.8, size=4))
b.append(rect(190, 72, 52, 38, fill=YEL[0], stroke=YEL[1], rx=3, sw=0.9))
b.append(text(216, 86, f"Evaluate on {it('b')}", 7.5, raw=True))
b.append(text(216, 96, "three scoring", 6.2, fill="#444444"))
b.append(text(216, 103, "rules", 6.2, fill="#444444"))
b.append('</g>')

# ------------------------------------------------ row 3: paired statistics and the outputs
b.append('<g id="statistics">')
b.append(elbow([(216, 110), (216, 118), (168, 118), (168, 124)], sw=0.8, size=4))
b.append(block(94, 124, 148, 24, PUR, "Statistics", "per image: bootstrap ×10,000; McNemar + Holm"))
b.append(line(168, 148, 168, 153, sw=0.8))
b.append(line(40, 153, 214, 153, sw=0.8))
pills = [(40, f"{it('G')}({it('b')})"), (98, f"𝒟({it('b')})"), (156, "Δ"),
         (214, f"{it('E')}({it('b')}, {it('c')})")]
for cx, lab in pills:
    b.append(arrow(cx, 153, cx, 159, sw=0.8, size=3.5))
    b.append(rect(cx - 25, 159, 50, 13, fill="#FFFFFF", stroke=INK, rx=6.5, sw=0.9))
    b.append(text(cx, 168.3, lab, 7.5, raw=True))
b.append('</g>')
b.append(text(W / 2, 184, "the same images on every build; one resample set shared by every quantity",
              6.2, style="italic", fill="#444444"))

(HERE / "fig_flow.svg").write_text(svg(W, H, "How the paired cross-build measurement is wired", "\n".join(b), FONT),
                                   encoding="utf-8")
print("wrote", HERE / "fig_flow.svg")
