"""Turns grids of characters into one self-playing SVG. No JavaScript, no GIF.

A frame is (chars, tones): two arrays of shape (rows, cols).
Tones: 0 faint, 1 ink, 2 signal, 3 green. Orange marks the thing worth looking at.
Green is only ever used for GitHub activity.
"""
import base64
import io
import os
from html import escape

from fontTools import subset
from fontTools.ttLib import TTFont

DATA = os.environ.get("ASCII_DATA", "data")
OUT = os.environ.get("ASCII_OUT", "../assets")
CW, CH, FS = 8, 14, 13.3333  # cell width, cell height, font size (JetBrains Mono advances 0.6 em)
THEMES = {
    "dark": ("#59626d", "#e9edf1", "#ff6a3d", "#39d353"),
    "light": ("#a3abb4", "#1c2127", "#d9400f", "#1a7f37"),
}


def font_uri(chars):
    font = TTFont(os.path.join(DATA, "font.woff2"))
    opts = subset.Options()
    opts.flavor, opts.layout_features = "woff2", []
    s = subset.Subsetter(opts)
    s.populate(text="".join(sorted(chars)))
    s.subset(font)
    font.flavor = "woff2"
    buf = io.BytesIO()
    font.save(buf)
    return "data:font/woff2;base64," + base64.b64encode(buf.getvalue()).decode()


def row_svg(chars, tones, y):
    n = len(chars)
    a = 0
    while a < n and chars[a] == " ":
        a += 1
    if a == n:
        return ""
    b = n
    while chars[b - 1] == " ":
        b -= 1
    out, run, tone = [], "", None
    for c, t in zip(chars[a:b], tones[a:b]):
        if c != " " and t != tone:
            if run:
                out.append((tone, run))
            run, tone = "", t
        run += c
    out.append((tone, run))
    # leading spaces before the first glyph are already trimmed
    body = "".join(
        escape(r, quote=False) if t == 1 else f'<tspan class="{"d.sg"[t]}">{escape(r, quote=False)}</tspan>'
        for t, r in out if r)
    return f'<text x="{a * CW}" y="{y * CH + 11}">{body}</text>'


def write(name, frames, fps, title, still=0, flat=False):
    """frames: {'dark': [...], 'light': [...]} or one list used for both themes."""
    if not isinstance(frames, dict):
        frames = {"dark": frames, "light": frames}
    for theme, fr in frames.items():
        faint, ink, signal, green = THEMES[theme]
        rows, cols = fr[0][0].shape
        used = {c for ch, _ in fr for c in ch.ravel()} | {" "}
        n, dur = len(fr), len(fr) / fps
        css = (
            f"@font-face{{font-family:J;src:url({font_uri(used)})}}"
            f"text{{font:{FS}px J,monospace;fill:{ink};white-space:pre}}.d{{fill:{faint}}}.s{{fill:{signal}}}.g{{fill:{green}}}"
            f"g{{visibility:hidden;animation:f {dur:.6f}s step-end infinite}}"
            f"@keyframes f{{0%{{visibility:visible}}{100 / n:.6f}%{{visibility:hidden}}}}"
            + ("svg{opacity:.999}g{opacity:.99}" if flat else "") +   # stops coloured fringes on thin lines
            f"@media(prefers-reduced-motion:reduce){{g{{animation:none}}#k{{visibility:visible}}}}"
        )
        parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {cols * CW} {rows * CH}" '
            f'width="{cols * CW}" height="{rows * CH}" role="img" xml:space="preserve"><title>{escape(title)}</title><style>{css}</style>'
        ]
        for i, (ch, tn) in enumerate(fr):
            key = ' id="k"' if i == still else ""
            body = "".join(row_svg(ch[r], tn[r], r) for r in range(rows))
            parts.append(f'<g{key} style="animation-delay:{(i - n) / fps:.6f}s">{body}</g>')
        parts.append("</svg>")
        path = os.path.join(OUT, f"{name}-{theme}.svg")
        with open(path, "w", encoding="utf-8") as f:
            f.write("".join(parts))
        print(path, f"{os.path.getsize(path) / 1024:.0f} KB, {n} frames")


def put(ch, tn, r, c, s, tone=1):
    for i, x in enumerate(s):
        if 0 <= r < ch.shape[0] and 0 <= c + i < ch.shape[1]:
            ch[r, c + i], tn[r, c + i] = x, tone


def box(ch, tn, r0, c0, r1, c1, tone=2, arm=4):
    """Corner brackets, the way a detector draws them."""
    for r, v in ((r0, 1), (r1, -1)):
        for c, h in ((c0, 1), (c1, -1)):
            put(ch, tn, r, c, "+", tone)
            for k in range(1, arm + 1):
                put(ch, tn, r, c + h * k, "-", tone)
            for k in range(1, max(2, arm // 2) + 1):
                put(ch, tn, r + v * k, c, "|", tone)
