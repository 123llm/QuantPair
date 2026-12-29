"""Small SVG drawing kit for the schematic figures (1 viewBox unit = 1 pt).

Every element is written as plain SVG: no <marker>, no filters, no gradients;
arrow heads are explicit triangles and text is real <text>, so the files pass
paper-master-prompt's svg_check.py and stay editable.
"""
from __future__ import annotations

import math

INK = "#222222"


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def text(x, y, s, size=7.5, anchor="middle", weight=None, style=None, fill=INK, raw=False):
    a = f' text-anchor="{anchor}"' if anchor != "start" else ""
    w = f' font-weight="{weight}"' if weight else ""
    st = f' font-style="{style}"' if style else ""
    body = s if raw else esc(s)
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}"{a}{w}{st} fill="{fill}">{body}</text>'


def lines(x, y, rows, size=7.5, lead=None, **kw):
    lead = lead or size * 1.22
    return "".join(text(x, y + k * lead, r, size=size, **kw) for k, r in enumerate(rows))


def rect(x, y, w, h, fill="#FFFFFF", stroke=INK, rx=3, sw=1.0, dash=None, opacity=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    o = f' fill-opacity="{opacity}"' if opacity is not None else ""
    return (f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" '
            f'fill="{fill}"{o} stroke="{stroke}" stroke-width="{sw}"{d}/>')


def line(x1, y1, x2, y2, stroke=INK, sw=1.0, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<path d="M{x1:.1f} {y1:.1f} L{x2:.1f} {y2:.1f}" stroke="{stroke}" '
            f'stroke-width="{sw}" fill="none"{d}/>')


def path(d, fill="none", stroke=INK, sw=1.0, dash=None, extra=""):
    da = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<path d="{d}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{da}{extra}/>'


def circle(cx, cy, r, fill="#FFFFFF", stroke=INK, sw=1.0):
    return f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'


def head(x, y, angle_deg, size=5.0, fill=INK):
    """A filled triangular arrow head whose tip is at (x, y)."""
    a = math.radians(angle_deg)
    bx, by = x - size * math.cos(a), y - size * math.sin(a)
    px, py = -math.sin(a) * size * 0.5, math.cos(a) * size * 0.5
    return (f'<path d="M{x:.1f} {y:.1f} L{bx + px:.1f} {by + py:.1f} L{bx - px:.1f} {by - py:.1f} Z" '
            f'fill="{fill}"/>')


def arrow(x1, y1, x2, y2, stroke=INK, sw=1.0, dash=None, size=5.0):
    ang = math.degrees(math.atan2(y2 - y1, x2 - x1))
    a = math.radians(ang)
    ex, ey = x2 - size * 0.8 * math.cos(a), y2 - size * 0.8 * math.sin(a)
    return line(x1, y1, ex, ey, stroke, sw, dash) + head(x2, y2, ang, size, stroke)


def elbow(points, stroke=INK, sw=1.0, dash=None, size=5.0):
    """A polyline with an arrow head on its last segment."""
    (xa, ya), (xb, yb) = points[-2], points[-1]
    ang = math.degrees(math.atan2(yb - ya, xb - xa))
    a = math.radians(ang)
    pts = points[:-1] + [(xb - size * 0.8 * math.cos(a), yb - size * 0.8 * math.sin(a))]
    d = "M" + " L".join(f"{px:.1f} {py:.1f}" for px, py in pts)
    return path(d, stroke=stroke, sw=sw, dash=dash) + head(xb, yb, ang, size, stroke)


def block_arrow(x, y, length, height=18, sw=1.4, fill="#FFFFFF", direction="right"):
    """Hollow block arrow (white body, black outline), tip at x + length."""
    sh = height * 0.45          # shaft thickness
    hl = min(height * 0.75, length * 0.45)
    if direction == "right":
        p = [(x, y - sh / 2), (x + length - hl, y - sh / 2), (x + length - hl, y - height / 2),
             (x + length, y), (x + length - hl, y + height / 2), (x + length - hl, y + sh / 2), (x, y + sh / 2)]
    else:                         # down: (x, y) is the top centre
        p = [(x - sh / 2, y), (x - sh / 2, y + length - hl), (x - height / 2, y + length - hl),
             (x, y + length), (x + height / 2, y + length - hl), (x + sh / 2, y + length - hl), (x + sh / 2, y)]
    d = "M" + " L".join(f"{a:.1f} {b:.1f}" for a, b in p) + " Z"
    return path(d, fill=fill, stroke=INK, sw=sw, extra=' stroke-linejoin="round"')


def robot(cx, top, fill, s=1.0, bands=None, screen="#FFFFFF"):
    """Square-headed cartoon robot; `bands` = list of (fill) for three chest stripes."""
    w, hh = 30 * s, 16 * s
    out = [line(cx, top, cx, top + 6 * s, sw=1.2 * s), circle(cx, top, 2.6 * s, fill="#D9534F", sw=1.0)]
    out.append(rect(cx - w / 2 * 0.8, top + 6 * s, w * 0.8, hh, fill="#FFFFFF", rx=4 * s, sw=1.4))
    out += [circle(cx - 5 * s, top + 6 * s + hh / 2, 2.2 * s, fill=INK, sw=0.5),
            circle(cx + 5 * s, top + 6 * s + hh / 2, 2.2 * s, fill=INK, sw=0.5)]
    by = top + 6 * s + hh + 2 * s
    bh = 24 * s
    out.append(rect(cx - w / 2, by, w, bh, fill=fill, rx=6 * s, sw=1.5))
    if bands:
        bw, bx = w * 0.62, cx - w * 0.31
        k = 0
        for col in bands:
            out.append(rect(bx, by + 4.5 * s + k * 5.4 * s, bw, 4.2 * s, fill=col, rx=1.5 * s, sw=0.9))
            k += 1
    else:
        out.append(rect(cx - w * 0.32, by + 5 * s, w * 0.64, 13 * s, fill=screen, rx=2.5 * s, sw=1.1))
        out.append(line(cx - w * 0.22, by + 9.5 * s, cx + w * 0.18, by + 9.5 * s, sw=1.0))
        out.append(line(cx - w * 0.22, by + 13.5 * s, cx + w * 0.05, by + 13.5 * s, sw=1.0))
    return "".join(out)


def picture(x, y, w, h, strokes=True, seed=0):
    """A small photograph: frame, hills and sun; red strokes mark a perturbation."""
    out = [rect(x, y, w, h, fill="#F2F2F2", rx=3, sw=1.2)]
    out.append(path(f"M{x + 0.12 * w:.1f} {y + 0.82 * h:.1f} L{x + 0.38 * w:.1f} {y + 0.42 * h:.1f} "
                    f"L{x + 0.55 * w:.1f} {y + 0.62 * h:.1f} L{x + 0.72 * w:.1f} {y + 0.34 * h:.1f} "
                    f"L{x + 0.9 * w:.1f} {y + 0.82 * h:.1f} Z", fill="#CFCFCF", sw=1.0))
    out.append(circle(x + 0.24 * w, y + 0.26 * h, 0.08 * min(w, h) + 0.6, fill="#FFD966", sw=0.8))
    if strokes:
        off = (seed % 3) * 0.08
        out.append(line(x + (0.18 + off) * w, y + 0.12 * h, x + 0.88 * w, y + (0.62 - off) * h,
                        stroke="#D9534F", sw=1.1))
        out.append(line(x + 0.1 * w, y + (0.34 + off) * h, x + (0.7 - off) * w, y + 0.92 * h,
                        stroke="#D9534F", sw=1.1))
    return "".join(out)


def face(cx, cy, r, happy=True, fill="#FFE699"):
    out = [circle(cx, cy, r, fill=fill, sw=1.1),
           circle(cx - r * 0.35, cy - r * 0.2, r * 0.11, fill=INK, sw=0.3),
           circle(cx + r * 0.35, cy - r * 0.2, r * 0.11, fill=INK, sw=0.3)]
    if happy:
        out.append(path(f"M{cx - r * 0.45:.1f} {cy + r * 0.18:.1f} Q{cx:.1f} {cy + r * 0.7:.1f} "
                        f"{cx + r * 0.45:.1f} {cy + r * 0.18:.1f}", sw=1.0))
    else:
        out.append(path(f"M{cx - r * 0.45:.1f} {cy + r * 0.5:.1f} Q{cx:.1f} {cy + r * 0.02:.1f} "
                        f"{cx + r * 0.45:.1f} {cy + r * 0.5:.1f}", sw=1.0))
    return "".join(out)


def warning(cx, cy, s=9.0):
    h = s * 0.87
    return (path(f"M{cx:.1f} {cy - h / 2:.1f} L{cx + s / 2:.1f} {cy + h / 2:.1f} L{cx - s / 2:.1f} {cy + h / 2:.1f} Z",
                 fill="#FFD43B", sw=1.0, extra=' stroke-linejoin="round"') +
            line(cx, cy - h / 2 + 2.6, cx, cy + h / 2 - 3.2, sw=1.1) + circle(cx, cy + h / 2 - 1.6, 0.6, fill=INK, sw=0.3))


def check(cx, cy, s=8.0, stroke="#3C9A3C"):
    return path(f"M{cx - s / 2:.1f} {cy:.1f} L{cx - s / 8:.1f} {cy + s * 0.38:.1f} L{cx + s / 2:.1f} {cy - s * 0.4:.1f}",
                stroke=stroke, sw=1.6, extra=' stroke-linecap="round" stroke-linejoin="round"')


def attacker(cx, top, s=1.0):
    """Hooded figure with red eyes behind a laptop with a bug on its screen."""
    out = [path(f"M{cx - 14 * s:.1f} {top + 40 * s:.1f} Q{cx - 16 * s:.1f} {top + 2 * s:.1f} {cx:.1f} {top:.1f} "
                f"Q{cx + 16 * s:.1f} {top + 2 * s:.1f} {cx + 14 * s:.1f} {top + 40 * s:.1f} Z", fill="#3A3A3A", sw=1.3),
           path(f"M{cx - 8 * s:.1f} {top + 20 * s:.1f} Q{cx:.1f} {top + 6 * s:.1f} {cx + 8 * s:.1f} {top + 20 * s:.1f} "
                f"Q{cx:.1f} {top + 26 * s:.1f} {cx - 8 * s:.1f} {top + 20 * s:.1f} Z", fill="#111111", sw=0.8),
           circle(cx - 3.2 * s, top + 17 * s, 1.4 * s, fill="#E03131", sw=0.3),
           circle(cx + 3.2 * s, top + 17 * s, 1.4 * s, fill="#E03131", sw=0.3),
           rect(cx - 12 * s, top + 29 * s, 24 * s, 13 * s, fill="#E8E8E8", rx=2, sw=1.2),
           circle(cx, top + 35.5 * s, 2.6 * s, fill="#D9534F", sw=0.7)]
    for dx in (-1, 1):
        out.append(line(cx + dx * 2.4 * s, top + 34 * s, cx + dx * 4.6 * s, top + 32.5 * s, sw=0.7))
        out.append(line(cx + dx * 2.4 * s, top + 37 * s, cx + dx * 4.6 * s, top + 38.5 * s, sw=0.7))
    return "".join(out)


def researcher(cx, top, s=1.0):
    return "".join([circle(cx, top + 9 * s, 8.5 * s, fill="#FCE4C4", sw=1.2),
                    path(f"M{cx - 8.5 * s:.1f} {top + 8 * s:.1f} Q{cx:.1f} {top - 3 * s:.1f} {cx + 8.5 * s:.1f} {top + 8 * s:.1f}"
                         f" Q{cx:.1f} {top + 3 * s:.1f} {cx - 8.5 * s:.1f} {top + 8 * s:.1f} Z", fill="#6B4226", sw=1.0),
                    circle(cx - 3 * s, top + 10 * s, 1.0 * s, fill=INK, sw=0.3),
                    circle(cx + 3 * s, top + 10 * s, 1.0 * s, fill=INK, sw=0.3),
                    path(f"M{cx - 3 * s:.1f} {top + 13.5 * s:.1f} Q{cx:.1f} {top + 16 * s:.1f} {cx + 3 * s:.1f} {top + 13.5 * s:.1f}", sw=0.8),
                    path(f"M{cx - 14 * s:.1f} {top + 38 * s:.1f} Q{cx - 14 * s:.1f} {top + 20 * s:.1f} {cx:.1f} {top + 20 * s:.1f}"
                         f" Q{cx + 14 * s:.1f} {top + 20 * s:.1f} {cx + 14 * s:.1f} {top + 38 * s:.1f} Z", fill="#4A78C2", sw=1.2),
                    rect(cx - 12 * s, top + 27 * s, 24 * s, 13 * s, fill="#E8E8E8", rx=2, sw=1.2),
                    circle(cx, top + 33.5 * s, 1.6 * s, fill="#FFFFFF", sw=0.8)])


def dial(cx, cy, r, frac=0.62, label=None):
    """A gauge: half circle, ticks and a needle at `frac` of the way round."""
    out = [path(f"M{cx - r:.1f} {cy:.1f} A{r:.1f} {r:.1f} 0 0 1 {cx + r:.1f} {cy:.1f} Z", fill="#FFF2CC", sw=1.3)]
    for k in range(5):
        a = math.pi - k * math.pi / 4
        out.append(line(cx + r * 0.78 * math.cos(a), cy - r * 0.78 * math.sin(a),
                        cx + r * math.cos(a), cy - r * math.sin(a), sw=0.9))
    a = math.pi - frac * math.pi
    out.append(line(cx, cy, cx + r * 0.72 * math.cos(a), cy - r * 0.72 * math.sin(a), stroke="#D9534F", sw=1.6))
    out.append(circle(cx, cy, 1.6, fill=INK, sw=0.5))
    return "".join(out)


def scale(cx, top, s=1.0):
    """A balance: post, beam and two pans."""
    out = [line(cx, top, cx, top + 26 * s, sw=1.4), line(cx - 9 * s, top + 26 * s, cx + 9 * s, top + 26 * s, sw=1.6),
           line(cx - 16 * s, top + 4 * s, cx + 16 * s, top + 4 * s, sw=1.4), circle(cx, top + 2 * s, 1.8 * s, fill=INK, sw=0.5)]
    for dx in (-16, 16):
        x = cx + dx * s
        out.append(line(x, top + 4 * s, x - 5 * s, top + 14 * s, sw=0.8))
        out.append(line(x, top + 4 * s, x + 5 * s, top + 14 * s, sw=0.8))
        out.append(path(f"M{x - 7 * s:.1f} {top + 14 * s:.1f} Q{x:.1f} {top + 20 * s:.1f} {x + 7 * s:.1f} {top + 14 * s:.1f} Z",
                        fill="#FFFFFF", sw=1.0))
    return "".join(out)


def pill(cx, cy, w, h, label, size=7.0, fill="#FFFFFF", stroke=INK, sw=1.0):
    return rect(cx - w / 2, cy - h / 2, w, h, fill=fill, stroke=stroke, rx=h / 2, sw=sw) + \
        text(cx, cy + 0.35 * size, label, size=size)


def photo(x, y, w, h, png, rx=3, sw=1.2):
    """A real image from the dataset (base64-embedded PNG, so the SVG stays
    self-contained), cropped to the frame and clipped to its rounded corners."""
    import base64
    from pathlib import Path
    data = base64.b64encode(Path(png).read_bytes()).decode("ascii")
    cid = f"photo-{x:.0f}-{y:.0f}"
    return (f'<clipPath id="{cid}"><rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}"/>'
            f'</clipPath><image x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
            f'preserveAspectRatio="xMidYMid slice" clip-path="url(#{cid})" '
            f'xlink:href="data:image/png;base64,{data}"/>' + rect(x, y, w, h, fill="none", rx=rx, sw=sw))


def svg(w, h, title, body, family):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
            f'width="{w}pt" height="{h}pt" viewBox="0 0 {w} {h}">\n'
            f'<title>{esc(title)}</title>\n<rect width="{w}" height="{h}" fill="#FFFFFF"/>\n'
            f'<g font-family="{family}">\n{body}\n</g>\n</svg>\n')
