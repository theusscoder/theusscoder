"""My last year on GitHub as a city at night. Each tower is two weeks: the busier they were,
the taller it stands and the more windows are lit. GARUDA flies over and switches the lights on.

A GitHub Action rebuilds this every day. Run by hand, it uses the last saved contributions.json."""
import json
import os
import urllib.request
import numpy as np
from engine import CH, CW, put, write
import hero

HERE = os.path.dirname(os.path.abspath(__file__))
SAVED = os.path.join(HERE, "contributions.json")
COLS, ROWS, FPS, GROUND = 150, 40, 12, 37
FLY, HOLD = 100, 44
LEVEL = {"NONE": 0, "FIRST_QUARTILE": 1, "SECOND_QUARTILE": 2, "THIRD_QUARTILE": 3, "FOURTH_QUARTILE": 4}


def contributions():
    token, user = os.environ.get("CITY_TOKEN"), os.environ.get("GITHUB_USER", "theusscoder")
    if token:
        q = ("query($u:String!){user(login:$u){contributionsCollection{contributionCalendar{"
             "weeks{firstDay contributionDays{contributionLevel}}}}}}")
        r = urllib.request.Request("https://api.github.com/graphql", json.dumps({"query": q, "variables": {"u": user}}).encode(),
                                   {"Authorization": f"bearer {token}", "Content-Type": "application/json"})
        with urllib.request.urlopen(r, timeout=30) as f:
            weeks = json.load(f)["data"]["user"]["contributionsCollection"]["contributionCalendar"]["weeks"]
        data = [{"week": w["firstDay"], "days": [LEVEL[d["contributionLevel"]] for d in w["contributionDays"]]} for w in weeks]
        with open(SAVED, "w") as f:
            json.dump(data, f)
    with open(SAVED) as f:
        return json.load(f)


def towers(weeks):
    rng = np.random.default_rng(7)
    pairs = [weeks[max(0, i - 1):i + 1] for i in range(len(weeks) - 1, -1, -2)][::-1]
    xs = np.linspace(1, COLS - 1, len(pairs) + 1).round().astype(int)
    out = []
    for pr, a, b in zip(pairs, xs, xs[1:]):
        act = sum(sum(w["days"]) for w in pr)
        h = min(27, int(4 + rng.integers(0, 4) + 1.25 * act))
        w = b - a - (1 if rng.random() < .35 else 0)
        slots = [(f, c) for f in range(2, h) for c in range(1, w - 1, 2)]
        lit = [slots[k] for k in rng.permutation(len(slots))[:act]]
        out.append(dict(x=a, w=w, h=h, lit=lit, act=act, month=pr[-1]["week"]))
    return out


def main():
    T = towers(contributions())
    rng = np.random.default_rng(3)
    sky = np.full((ROWS, COLS), " ")
    for _ in range(70):
        sky[rng.integers(0, 24), rng.integers(0, COLS)] = rng.choice([".", ".", "'", "+"])
    far, x = np.zeros(COLS, int), 0                                 # a hazy skyline behind mine
    while x < COLS:
        w = rng.integers(5, 12)
        far[x:x + w] = rng.integers(5, 14)
        x += w
    for c in range(COLS):
        top = GROUND - far[c]
        sky[top:GROUND, c] = " "
        for r in range(top, GROUND):
            if (r + c) % 2 == 0:
                sky[r, c] = "."
    roof = np.array([GROUND - max([t["h"] for t in T if t["x"] - 9 <= c < t["x"] + t["w"] + 9] + [4]) for c in range(COLS)])
    smooth = np.convolve(np.pad(roof, 14, "edge"), np.ones(29) / 29, "valid")
    hero.ROWS, hero.COLS = ROWS, COLS                               # same drone as the header, smaller
    tall = max(T, key=lambda t: t["h"])
    frames = []
    for i in range(FLY + HOLD):
        ch, tn = sky.copy(), np.zeros((ROWS, COLS), int)
        u = i / (FLY - 1)
        dx = -14 + u * (COLS + 28)
        dy = max(4.5, smooth[int(np.clip(dx, 0, COLS - 1))] - 7) + .7 * np.sin(i / 5)
        flying = i < FLY
        for t in T:
            top, x, w = GROUND - t["h"], t["x"], t["w"]
            seen = not flying or x + w / 2 < dx
            ch[top:GROUND, x:x + w] = " "
            tn[top:GROUND, x:x + w] = 0
            put(ch, tn, top, x, "." + "-" * (w - 2) + ".", 1 if seen else 0)
            for r in range(top + 1, GROUND):
                put(ch, tn, r, x, "|", 1 if seen else 0)
                put(ch, tn, r, x + w - 1, "|", 1 if seen else 0)
                for c in range(x + 1, x + w - 1, 2):
                    if r - top >= 2:
                        put(ch, tn, r, c, ":", 0)
            if seen:
                for f, c in t["lit"]:
                    put(ch, tn, top + f, x + c, "@", 3)
        put(ch, tn, GROUND - tall["h"] - 1, tall["x"] + tall["w"] // 2, "*" if i % 12 < 6 else "'", 2 if i % 12 < 6 else 0)
        put(ch, tn, GROUND, 0, "=" * COLS, 0)
        last = ""
        for t in T:
            m = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()[int(t["month"][5:7]) - 1]
            if m != last and t["x"] < COLS - 4:
                put(ch, tn, GROUND + 2, t["x"], m, 0)
            last = m
        if flying:
            base = int(dy + 4)
            for r in range(base, GROUND):                            # the search beam
                s = (r - base) * .28 + 1
                for c in (dx - s, dx + s):
                    if r % 2 == 0:
                        put(ch, tn, r, int(round(c)), ".", 2)
            a, l = hero.drone(dx, dy, 58, hero.rot(.5 + .25 * np.sin(i / 9), -.42, -.16), i * 1.9)
            halo = a > .1
            on = a > .4
            ch[halo], tn[halo] = " ", 0
            ch[on] = hero.RAMP[np.clip((l * len(hero.RAMP)).astype(int), 0, len(hero.RAMP) - 1)][on]
            tn[on] = 2
        frames.append((ch, tn))
    write("city", frames, FPS, "My last year on GitHub as a city at night. Taller towers with more green windows are busier weeks", still=len(frames) - 1, flat=True)
    print("lit windows", sum(len(t["lit"]) for t in T), "activity", sum(t["act"] for t in T), [t["h"] for t in T])


if __name__ == "__main__":
    main()
