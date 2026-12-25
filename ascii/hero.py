"""GARUDA: a quadcopter, ray-marched into text, flies through my name while a tracker follows it.
The letters are cut out of source code from my speech emotion model."""
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from engine import CH, CW, DATA, box, put, write

ROWS, COLS, N, FPS = 42, 150, 96, 12
FONT = os.environ.get("NAME_FONT", "ArchivoBlack-Regular.ttf")
RAMP = np.array(list("-=+*oxa#%8@@"))
rng = np.random.default_rng(4)


def name_mask():
    """Each letter is set separately so there is always a clear gap between neighbours."""
    m = np.zeros((ROWS, COLS), bool)
    for word, top, left in (("SHRIDHAR", 3, 1), ("UDAYAGIRI", 23, 1)):
        f, gap, tall = ImageFont.truetype(FONT, 400), 3, 16
        boxes = [f.getbbox(c) for c in word]
        cap = f.getbbox("H")
        w = [bx[2] - bx[0] for bx in boxes]
        k = (COLS - 2 - gap * (len(word) - 1)) / sum(w)
        c = left
        for ch, bx, wi in zip(word, boxes, w):
            t = Image.new("L", (wi, cap[3] - cap[1]), 0)
            ImageDraw.Draw(t).text((-bx[0], -cap[1]), ch, font=f, fill=255)
            n = int(round(wi * k))
            n = min(n, COLS - 1 - c)
            m[top:top + tall, c:c + n] = np.asarray(t.resize((n, tall), Image.BOX)) > 120
            c += n + gap
    return m


def code_grid():
    src = " ".join(open(os.path.join(DATA, "name_text.py"), encoding="utf-8").read().split())
    src = "".join(c for c in src if c.isalnum() and ord(c) < 127)   # punctuation is too light to hold a letter
    return np.array(list((src * 9)[: ROWS * COLS])).reshape(ROWS, COLS)


def rot(yaw, pitch, roll):
    cy, sy, cp, sp, cr, sr = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch), np.cos(roll), np.sin(roll)
    return (np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]]) @ np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
            @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]))


def sdf(p, spin):
    x, y, z = p[..., 0], p[..., 1], p[..., 2]
    q = np.stack([np.abs(x) - .30, np.abs(y) - .10, np.abs(z) - .42], -1)
    d = np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(q.max(-1), 0) - .06
    d = np.minimum(d, np.sqrt(x**2 + (y + .24)**2 + (z - .36)**2) - .14)          # camera
    for s in (1, -1):
        u, v = (x + s * z) / 2**.5, (x - s * z) / 2**.5
        d = np.minimum(d, np.maximum(np.hypot(v, y - .04) - .085, np.abs(u) - 1.15))  # arms
    ax, az = np.abs(x) - .81, np.abs(z) - .81
    rad = np.hypot(ax, az)
    d = np.minimum(d, np.maximum(rad - .10, np.abs(y - .12) - .13))               # motors
    d = np.minimum(d, np.hypot(rad - .52, y - .2) - .065)                        # guards
    a = spin * np.sign(x) * np.sign(z)
    bu, bv = ax * np.cos(a) + az * np.sin(a), -ax * np.sin(a) + az * np.cos(a)
    d = np.minimum(d, np.maximum(np.maximum(np.abs(bv) - .075, np.abs(bu) - .5), np.abs(y - .28) - .03))
    for s in (1, -1):                                                              # skids
        d = np.minimum(d, np.maximum(np.hypot(x - s * .36, y + .42) - .035, np.abs(z) - .5))
        d = np.minimum(d, np.maximum(np.hypot(x - s * .34, np.abs(z) - .28) - .03, np.abs(y + .27) - .16))
    return d


def drone(cx, cy, scale, R, spin):
    ss = 2
    c = (np.arange(COLS * ss) + .5) / ss
    r = (np.arange(ROWS * ss) + .5) / ss
    X, Y = np.meshgrid((c - cx) * CW / scale, -(r - cy) * CH / scale)
    near = (np.abs(X) < 1.75) & (np.abs(Y) < 1.5)
    o = np.stack([X[near], Y[near], np.full(near.sum(), -2.2)], -1) @ R
    dv = np.array([0, 0, 1.]) @ R
    t = np.zeros(len(o))
    for _ in range(48):
        t += np.clip(sdf(o + t[:, None] * dv, spin), 0, .4) * .9
    p = o + t[:, None] * dv
    hit = sdf(p, spin) < .02
    e = 1e-2
    g = np.stack([sdf(p + e * np.eye(3)[k], spin) - sdf(p - e * np.eye(3)[k], spin) for k in range(3)], -1)
    g /= np.linalg.norm(g, axis=-1, keepdims=True) + 1e-9
    light = np.array([-.5, .6, -.65]) @ R
    lum = np.clip(-.05 + 1.05 * np.clip(g @ (light / np.linalg.norm(light)), 0, 1), 0, 1)
    A, L = np.zeros(X.shape), np.zeros(X.shape)
    A[near], L[near] = hit, lum * hit
    cell = lambda M: M.reshape(ROWS, ss, COLS, ss).mean((1, 3))
    a, l = cell(A), cell(L)
    return a, np.where(a > 0, l / np.maximum(a, 1e-6), 0)


def path(u):
    w = 2 * np.pi * u
    return 75 + 46 * np.sin(w), 20.5 + 8 * np.sin(2 * w + .5), 112 + 20 * np.cos(w)


def main():
    mask, code = name_mask(), code_grid()
    rr, cc = np.mgrid[0:ROWS, 0:COLS]
    jitter = rng.uniform(-1, 1, (ROWS, COLS, 2))
    frames, push = [], np.zeros((ROWS, COLS, 2))
    for i in range(-N // 2, N):                      # warm up so the loop closes
        u = (i % N) / N
        x, y, s = path(u)
        x2, y2, _ = path(u + 1 / N)
        vx, vy = (x2 - x) * CW, (y2 - y) * CH
        # rotor wash shoves letters away; springs bring them home
        dx, dy = (cc - x) * CW, (rr - y - 1) * CH
        dist = np.hypot(dx, dy) + 1e-6
        f = np.clip(1 - dist / (s * 2.0), 0, 1) ** 1.3
        want = np.stack([dx / dist * f * 11 + jitter[..., 0] * f * 6, dy / dist * f * 5 + jitter[..., 1] * f * 3], -1)
        k = np.where(np.abs(want).sum(-1) > np.abs(push).sum(-1), .6, .16)[..., None]
        push += (want - push) * k
        if i < 0:
            continue
        ch, tn = np.full((ROWS, COLS), " "), np.ones((ROWS, COLS), int)
        R = rot(2 * np.pi * u + .4, -.95 + .02 * vy, -.018 * vx)
        a, l = drone(x, y, s, R, i * 2 * np.pi * 11 / N)
        halo = a > .12
        for _ in range(1):
            h = halo.copy()
            h[1:] |= halo[:-1]; h[:-1] |= halo[1:]; h[:, 1:] |= halo[:, :-1]; h[:, :-1] |= halo[:, 1:]
            halo = h
        for r, c in zip(*np.nonzero(mask)):
            px, py = push[r, c]
            r2, c2 = int(round(r + py)), int(round(c + px))
            if 0 <= r2 < ROWS and 0 <= c2 < COLS and not halo[r2, c2]:
                moved = abs(px) + abs(py) > 2.2
                ch[r2, c2], tn[r2, c2] = code[r, c], 0 if moved else 1
        on = a > .4
        ch[on] = RAMP[np.clip((l * len(RAMP)).astype(int), 0, len(RAMP) - 1)][on]
        tn[on] = 2
        rs, cs = np.nonzero(on)
        r0, r1, c0, c1 = rs.min() - 1, rs.max() + 1, cs.min() - 3, cs.max() + 3
        lx, ly = path(u - 1.6 / N)[0] - x, path(u - 1.6 / N)[1] - y       # the tracker is a beat behind
        r0, r1, c0, c1 = (int(round(v)) for v in (r0 + ly, r1 + ly, c0 + lx, c1 + lx))
        box(ch, tn, r0, c0, r1, c1)
        put(ch, tn, r0, c0 + 6, " garuda ", 2)
        frames.append((ch, tn))
    write("hero", frames, FPS, "Shridhar Udayagiri, written in source code, with GARUDA, my drone, flying through the letters", still=8)


if __name__ == "__main__":
    main()
