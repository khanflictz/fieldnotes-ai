"""Useful parts of each clip, judged from measurements, sounds and what the picture model saw. Suggestions only."""

import json
import re

LAUGH = {"laughter", "giggling", "chuckle_chortle", "belly_laugh", "baby_laughter", "snicker"}
CHEER = {"cheering", "applause", "clapping"}
SPECIAL = {"golden", "blue_hour", "neon", "backlit"}
T, SHARP, LIGHT, CLIP, PEOPLE, FACES, APPEAL, SPEED, SHAKE, ACT, CHANGE = range(11)


def quality(sharp, light, clipped, shake=0.0):
    """0 to 1 from measurements only: sharpness, light, steadiness. Says nothing about beauty."""
    a = min(1, max(0, sharp - 6) / 34)
    b = 1 - min(1, abs(light - 0.47) / 0.47) ** 2
    k = 1 - min(1, clipped * 2.5)
    s = 1 - min(1, max(0, (shake or 0) - 0.02) / 0.3)
    return round(0.4 * a + 0.2 * b + 0.15 * k + 0.25 * s, 3)


def cinematic(appeal, interest, light, daytime, brightness):
    """0 to 1, an AI estimate: Apple's picture appeal plus the local model's interest. Apple's score is harsh on the dark, so night, silhouettes and special light get that back."""
    if appeal is None:
        return None
    a = (appeal + 1) / 2
    if daytime == "night" or (brightness or 1) < 0.22 or light in ("neon", "backlit", "blue_hour"):
        a = 0.5 + a * 0.45 if a < 0.8 else a
    return round(min(1, max(0, 0.6 * a + 0.3 * ((interest or 2) - 1) / 4 + (0.1 if light in SPECIAL else 0))), 2)


def roles(guess, shot, people, expression, laughing, cine, daytime, motion):
    """The model likes to call everything b-roll and a journey, so each role also needs a sign that can be checked."""
    smile = expression in ("smiling", "laughing", "surprised")
    need = dict(
        establishing=shot in ("wide", "aerial"),
        detail=shot in ("close-up", "extreme_close-up"),
        human_moment=people,
        reaction=people and (smile or laughing),
        emotional=people,
        funny=laughing or expression == "laughing",
        opening_hook=(cine or 0) >= 0.7,
        climax=(cine or 0) >= 0.74,
    )
    out = [r for r in dict.fromkeys(guess) if need.get(r, True)]
    if (cine or 0) >= 0.74 and shot in ("wide", "aerial") and "opening_hook" not in out:
        out.append("opening_hook")
    if (daytime == "sunrise_or_sunset" or motion == "pull out") and shot in ("wide", "aerial", "medium") and "closing" not in out:
        out.append("closing")
    if laughing and people and "funny" not in out:
        out.append("funny")
    return out or ["b_roll"]


def direction(text, motion):
    """The model says "right" for nearly every pan, so the measured direction is used, or none if it was not measured."""
    true = motion[4:] if motion in ("pan left", "pan right") else ""

    def fix(m):
        lead, gap = m[1], m[2]
        return f"{lead}{gap}{true}" if true else lead + re.sub(r"(?:\s+to)?(?:\s+the)?\s+$", "", gap)

    text = (
        re.sub(
            r"\b((?:pan|move|shift|turn|sweep|swing)(?:s|ing)?(?:\s+(?:slightly|slowly|quickly|smoothly|gently|further|back))?)((?:\s+to\s+the)?\s+)(?:left|right)\b",
            fix,
            text or "",
            flags=re.I,
        )
        if re.search(r"\bcamera\b", text or "", re.I)
        else text
    )
    if motion in ("tilt up", "tilt down"):
        text = re.sub(
            r"\b(tilts?(?:\s+(?:slightly|slowly))?\s+)(up|down)(wards?)?\b",
            lambda m: m[1] + motion[5:] + (m[3] or ""),
            text or "",
            flags=re.I,
        )
    return text


def emotion(feeling, expression, laughing):
    """0 to 1, an AI estimate of how much human feeling can be seen or heard."""
    return round(
        min(
            1,
            0.6 * ((feeling or 1) - 1) / 4
            + (0.25 if expression in ("smiling", "laughing", "surprised") else 0)
            + (0.25 if laughing else 0),
        ),
        2,
    )


def steady(line, start, end, step):
    """The best few seconds of a longer shot: steady, sharp, well framed."""
    if end - start < 3 or len(line) < 3:
        return None
    want = min(6.0, max(2.5, (end - start) * 0.5))
    best = None
    for i in range(len(line)):
        k = [x for x in line[i:] if x[T] <= line[i][T] + want + 0.01]
        a, b = line[i][T], min(end, line[i][T] + want)
        if b - a < 2.4:
            break
        q = sum(quality(x[SHARP], x[LIGHT], x[CLIP], x[SHAKE]) for x in k) / len(k)
        v = q + 0.15 * sum(x[APPEAL] for x in k) / len(k) - 0.1 * (a - start < 0.3)
        if best is None or v > best[0]:
            best = (v, a, b, q)
    return best


def build(c, asset_id):
    a = c.execute("SELECT * FROM assets WHERE id=?", (asset_id,)).fetchone()
    c.execute("DELETE FROM moments WHERE asset_id=? AND tier=2", (asset_id,))
    if a["kind"] != "video":
        return
    noise = c.execute("SELECT * FROM sounds WHERE asset_id=?", (asset_id,)).fetchall()
    out = []
    for s in c.execute("SELECT * FROM segments WHERE asset_id=? AND basic=0 ORDER BY idx", (asset_id,)).fetchall():
        d = json.loads(s["detail"] or "{}")
        line = d.get("line") or []
        step = d.get("step") or 1.0
        lo, hi = s["start"], s["end"]
        if not line:
            continue

        def q(x, y):
            k = [v for v in line if x - step <= v[T] <= y + step] or line
            return round(sum(quality(v[SHARP], v[LIGHT], v[CLIP], v[SHAKE]) for v in k) / len(k), 2)

        def add(x, y, kind, what, why, conf, margin):
            x, y = max(lo, x), min(hi, y)
            if y - x < 1.5:  # leave room to cut
                g = (1.5 - (y - x)) / 2
                x, y = max(0, x - g), min(a["duration"] or hi, y + g)
            if y - x >= 0.8:
                out.append(
                    dict(
                        asset_id=asset_id,
                        segment_id=s["id"],
                        start=round(x, 1),
                        end=round(y, 1),
                        kind=kind,
                        what=what[:300],
                        why=why[:160],
                        quality=q(x, y),
                        cinematic=s["cinematic"],
                        confidence=round(conf, 2),
                        margin=round(margin, 1),
                    )
                )

        m, times = d.get("moment"), d.get("times") or []
        loud = [n for n in noise if n["name"] in LAUGH and n["conf"] >= 0.5 and n["end"] > lo and n["start"] < hi]
        if m and m["kind"] != "none" and len(times) > 1:
            i, j = sorted((min(len(times), m["first"]) - 1, min(len(times), m["last"]) - 1))
            gap = (times[-1] - times[0]) / (len(times) - 1)
            kind = m["kind"]
            if kind == "laughter" and not loud and s["expression"] != "laughing":
                kind = "reaction"
            if kind in ("reaction", "interaction") and not s["people"] and not any(v[PEOPLE] for v in line):
                kind = "movement"  # a face or person was never found, so do not call it a reaction
            x, y = times[i] - (0 if i == j else 0), times[j]
            x, y = (x - gap / 2, y + gap / 2) if i == j else (x, y)
            k = [v for v in line if x - 0.1 <= v[T] <= y + 0.1]
            moved = max((v[ACT] for v in k), default=0)
            changed = max((v[CHANGE] for v in k), default=0)
            whole = (y - x) / max(0.1, hi - lo) > 0.85 and hi - lo > 8
            words = (m["why"] + " " + (s["action"] or "")).lower()
            # A tiny pan is not a moment. The picture must really change, or something in it must really move.
            real = (
                (changed > 0.55 and "slight" not in words)
                if kind in ("reveal", "scenery_change", "arrival")
                else (moved > 0.03 or bool(s["people"]))
                if kind == "movement"
                else True
            )
            conf = (
                0.45
                + (0.15 if kind in ("reveal", "scenery_change", "arrival") and changed > 0.55 else 0)
                + (0.12 if kind in ("action", "movement", "interaction") and moved > 0.03 else 0)
                + (0.2 if loud and kind in ("laughter", "reaction") else 0)
                - (0.12 if whole else 0)
            )
            if real:
                add(x, y, kind, s["action"] or s["description"], m["why"], conf, gap / 2)
        for n in loud[:2]:
            add(
                n["start"] - 0.5,
                n["end"] + 0.5,
                "laughter",
                s["action"] or s["description"],
                f"Laughter can be heard ({n['conf']:.0%} sure)",
                0.35 + 0.5 * n["conf"],
                0.8,
            )
        for n in [n for n in noise if n["name"] in CHEER and n["conf"] >= 0.6 and lo <= n["start"] < hi][:1]:
            add(
                n["start"] - 0.5,
                n["end"] + 0.5,
                "reaction",
                s["description"],
                f"{n['name'].capitalize()} can be heard ({n['conf']:.0%} sure)",
                0.3 + 0.4 * n["conf"],
                0.8,
            )
        b = steady(line, lo, hi, step)
        if b and b[3] >= 0.5:
            add(b[1], b[2], "steady_shot", s["description"], "Steadiest and sharpest part of this shot", 0.5 + 0.3 * b[3], step / 2)
        elif hi - lo < 3 and (s["quality"] or 0) >= 0.5 and hi - lo >= 1:
            add(lo, hi, "steady_shot", s["description"], "Short, clean shot", 0.5 + 0.3 * s["quality"], 0.1)
    # Two suggestions for nearly the same seconds become one. The one that says more wins.
    out.sort(key=lambda m: (m["kind"] == "steady_shot", -m["confidence"]))
    keep = []
    for m in out:
        same = next(
            (
                k
                for k in keep
                if (min(m["end"], k["end"]) - max(m["start"], k["start"])) / (max(m["end"], k["end"]) - min(m["start"], k["start"])) > 0.7
            ),
            None,
        )
        if same is None:
            keep.append(m)
        elif m["kind"] == "steady_shot":
            same["why"] = (same["why"] + "; also the steadiest part")[:160]
    for m in keep[:8]:
        c.execute(f"INSERT INTO moments({','.join(m)}) VALUES({','.join('?' * len(m))})", tuple(m.values()))
