"""Builds a rough cut that follows a song. Chooses footage, lands visual moments on musical ones, and decides when to cut and when to hold.
Works in seconds from the start of the video. Frames are only worked out at export, from absolute times, so nothing can drift."""

import json
import math
import re
import time
import numpy as np
import anchors
import core
import moments
import music
import search

# One engine, small presets. slow/fast: shot seconds at the lowest and highest energy. The rest are weights.
STYLES = dict(
    cinematic_travel=dict(slow=4.8, fast=1.7, cine=1.0, people=0.45, chrono=0.2, motion=0.5, feel=0.4),
    emotional_documentary=dict(slow=5.4, fast=2.4, cine=0.6, people=1.0, chrono=0.8, motion=0.3, feel=1.0),
    high_energy=dict(slow=2.6, fast=0.9, cine=0.6, people=0.5, chrono=0.1, motion=1.0, feel=0.3),
    luxury_travel=dict(slow=5.0, fast=2.3, cine=1.3, people=0.2, chrono=0.1, motion=0.3, feel=0.2),
    personal_vlog=dict(slow=3.8, fast=1.5, cine=0.4, people=1.1, chrono=1.0, motion=0.4, feel=0.7),
    atmospheric=dict(slow=6.2, fast=3.0, cine=1.0, people=0.1, chrono=0.1, motion=0.6, feel=0.4),
    adventure=dict(slow=3.6, fast=1.2, cine=0.7, people=0.6, chrono=0.3, motion=0.9, feel=0.4),
)
NEED = dict(
    introduction=dict(roles=("establishing", "opening_hook", "journey", "b_roll"), shot=("wide", "aerial")),
    build=dict(roles=("journey", "challenge", "action", "transition"), shot=()),
    climax=dict(roles=("reveal", "climax", "opening_hook", "establishing"), shot=("wide", "aerial")),
    breakdown=dict(roles=("human_moment", "detail", "emotional", "reflection", "reaction"), shot=("close-up", "medium")),
    calm=dict(roles=("human_moment", "detail", "reflection", "emotional"), shot=("medium", "close-up")),
    developing=dict(roles=("journey", "b_roll", "detail", "human_moment"), shot=("medium",)),
    intense=dict(roles=("action", "journey", "reveal", "challenge"), shot=()),
    ending=dict(roles=("closing", "reflection", "emotional"), shot=("wide", "aerial")),
    quiet=dict(roles=(), shot=()),
)
ASPECTS = {"9:16": (1080, 1920), "16:9": (1920, 1080), "1:1": (1080, 1080), "4:5": (1080, 1350)}
VIEW = ("reveal", "obstruction_clear", "composition_change", "lighting_change")
NICE = (
    "sea_waves",
    "ocean",
    "waterfall",
    "stream_burbling",
    "engine",
    "engine_accelerating_revving",
    "motorcycle",
    "person_walking",
    "footsteps",
    "bird",
    "bird_vocalization",
    "bird_chirp_tweet",
    "insect",
    "cricket_chirp",
    "crowd",
    "chatter",
    "boat_water_vehicle",
    "rain",
    "frying_food",
    "dishes_pots_pans",
    *moments.LAUGH,
    *moments.CHEER,
)
DAY = dict(day=0, sunrise_or_sunset=1, night=2)
SHAPE = dict(wide=0, aerial=0, medium=1, pov=1, selfie=1)
r2 = lambda x: round(float(x), 2)
r3 = lambda x: round(float(x), 3)


# ---- the song's side ----


def section_at(m, t):
    return next((s for s in reversed(m["sections"]) if s["start"] <= t + 0.02), m["sections"][0])


def energy(m, a, b):
    e = m["energy"]
    i, j = int(a * 2), max(int(a * 2) + 1, int(math.ceil(b * 2)))
    v = e[i:j] or e[-1:]
    lo, hi = np.percentile(e, 10), np.percentile(e, 95)
    return float(np.clip((np.mean(v) - lo) / (hi - lo), 0, 1)) if hi - lo > 0.12 else 0.5


def grid(m, r0, dur):
    """Places where a cut makes musical sense, with how much. Times count from the start of the video."""
    g = []

    def add(ts, w, kind):
        g.extend((t - r0, w, kind) for t in ts if 0.05 < t - r0 < dur - 0.05)

    add([s["start"] for s in m["sections"]], 1, "section")
    add([c["time"] for c in m["climaxes"]], 1, "climax")
    add([d["time"] for d in m["drops"]], 0.95, "drop")
    add([p["end"] for p in m["pauses"]], 0.85, "end of a pause")
    add([p["start"] for p in m["pauses"]], 0.5, "start of a pause")
    add(m["phrases"], 0.75, "phrase")
    add(m["bars"], 0.55, "bar")
    add(m["beats"], 0.28, "beat")
    for a in m["accents"]:
        add([a["time"]], 0.35 + 0.3 * a["strength"], "accent")
    if not m["beats"]:
        [add([t], 0.12 + 0.3 * s, "hit") for t, s in m["hits"] if s > 0.15]
    g.sort(key=lambda x: (-x[1], x[0]))
    keep = []
    for x in g:
        if all(abs(x[0] - k[0]) > 0.07 for k in keep):
            keep.append(x)
    keep.sort()
    out = [(0.0, 1, "start")]
    for x in [*keep, (dur, 1, "end")]:  # where the song gives nothing, a cut may still fall quietly in between
        gap = x[0] - out[-1][0]
        if gap > 1.3:
            n = int(gap / 0.6)
            a = out[-1][0]
            out += [(a + gap * i / n, 0, "free") for i in range(1, n)]
        out.append(x)
    return out


def turning_points(m, r0, dur):
    """The few musical moments worth a visual event, strongest first."""
    e = [
        dict(time=c["time"], kind="climax", strength=c["score"], confidence=c["confidence"], plus_minus=c["plus_minus"], how=c["how"])
        for c in m["climaxes"]
        if c["confidence"] >= 0.4
    ]
    e += [
        dict(time=d["time"], kind="drop", strength=min(0.7, 0.3 + d["db"] / 40), confidence=0.7, plus_minus=0.02, how="sudden lift")
        for d in m["drops"]
    ]
    out = []
    for x in sorted(e, key=lambda x: -x["strength"]):
        t = x["time"] - r0
        if 2.4 <= t <= dur - 2 and all(abs(x["time"] - y["time"]) > 6.5 for y in out):
            out.append(dict(x, at=t))
    return out[: max(1, int(dur / 10))]


def cuts(g, a, b, want, cap):
    """Best cut points between a and b: near the wanted length, on strong musical places, and never all the same length."""
    pts = [(a, 1, "")] + [x for x in g if a + 0.3 < x[0] < b - 0.3] + [(b, 1, "")]
    n = len(pts)
    best = [(1e9, None)] * n
    best[0] = (0, None)
    lens = {}
    for j in range(1, n):
        for i in range(j - 1, -1, -1):
            l = pts[j][0] - pts[i][0]
            if l > cap * 1.02 and not (i == 0 and j == n - 1 and n == 2):
                break
            if l < 0.5 or best[i][0] >= 1e9:
                continue
            w = want((pts[i][0] + pts[j][0]) / 2, len(lens)) * (1.18 if int(pts[i][0] * 1.7) % 3 == 0 else 0.88)
            same = 0.5 if i in lens and abs(lens[i] / l - 1) < 0.06 else 0
            c = (
                best[i][0] + 1.25 * abs(math.log(l / w)) ** 1.3 * max(1, l / w) + same * 0.8 + (0.5 * (1 - pts[j][1]) if j < n - 1 else 0)
            )  # one long shot must not look cheaper than several right ones
            if c < best[j][0]:
                best[j] = (c, i)
                lens[j] = l
    if best[-1][0] >= 1e9:
        return None
    out, j = [], n - 1
    while j is not None:
        out.append(pts[j])
        j = best[j][1]
    return out[::-1]


# ---- the footage's side ----


class Clip:
    """Everything the choices need about one scene, loaded once."""

    def __init__(self, r, base):
        c = core.db()
        self.id, self.asset, self.r, self.base = r["id"], r["asset_id"], r, base
        self.trace = anchors.trace(self.id)
        d = r["duration"]
        lo, hi = (self.trace.lo, self.trace.hi) if self.trace else (r["start"], r["end"])
        self.lo, self.hi = max(lo, 0.15), min(hi, d - 0.25)  # the first and last moments of a recording are usually the button press
        self.anchors = anchors.of(self.id)
        self.roles = set(json.loads(r["roles"] or "[]"))
        self.cine, self.q, self.feel = r["cinematic"] or 0.4, r["quality"] or 0.4, r["emotion"] or 0
        self.people = bool(r["people"]) or bool(
            re.search(
                r"\b(man|woman|people|person|girl|boy|child|children|crowd|friends?|couple|women|men)\b", r["description"] or "", re.I
            )
        )
        self.day = DAY.get(r["daytime"], 0)
        self.env, self.shape = r["environment"], SHAPE.get(r["shot"], 2 if r["shot"] else 1)
        self.look = search.image_vec.one(self.id)
        self.tall = (r["height"] or 0) > (r["width"] or 0)
        self.said = [
            (t["start"], t["end"]) for t in c.execute("SELECT start,end FROM transcripts WHERE asset_id=? AND status='ok'", (self.asset,))
        ]
        self.best = [(m["start"], m["end"], m["confidence"]) for m in c.execute("SELECT * FROM moments WHERE segment_id=?", (self.id,))]
        self.sounds = [dict(s) for s in c.execute("SELECT * FROM sounds WHERE asset_id=? AND conf>=.45", (self.asset,))]
        self.audio = json.loads(r["audio"] or "{}")
        self.wish = {}

    def room(self):
        return self.hi - self.lo


def table(ids):
    return {
        r["id"]: r
        for r in core.db().execute(
            f"SELECT s.*,a.kind,a.duration,a.width,a.height,a.created,a.event_id,a.day aday,a.place,a.country,a.audio FROM segments s JOIN assets a ON a.id=s.asset_id WHERE a.kind='video' AND a.missing=0 AND s.basic=0 AND a.duration>=1 AND s.id IN ({','.join(map(str, ids)) or 0})"
        )
    }


def pool(p, wishes, size, say):
    """The shortlist: fully read videos that fit the request. Photos can never get in."""
    f = {k: p[k] for k in ("place", "date_from", "date_to", "event") if p.get(k)}
    tall = ASPECTS[p["aspect"]][1] > ASPECTS[p["aspect"]][0]
    f.update(kind="video", complete=True)
    found, notes, asked = {}, [], []
    score, rows, got, *_ = search.find(p.get("query") or "", **f)
    top = max(score.values(), default=1) or 1
    found = {k: v / top for k, v in score.items()}
    if len(found) < 12 and p.get("query"):
        more = search.find("", **f)[0]
        found.update({k: 0.1 for k in more if k not in found})
        notes.append("Few read clips match the words, so other clips from the same place and dates are used too.")
    for w in wishes:
        s = {}
        if w.get("query"):
            g = {**f, **{k: w[k] for k in ("place", "daytime", "role", "sound") if w.get(k)}}
            s = search.find(w["query"], **g)[0]
            hi, order = max(s.values(), default=1) or 1, sorted(s, key=lambda k: -s[k])
            s = {k: (s[k] / hi) ** 1.5 * (1 if i < 12 else 0.3) for i, k in enumerate(order[:30])}
        elif any(w.get(k) for k in ("place", "daytime", "role", "sound", "people")):
            s = {
                k: 0.8
                for k in search.find("", **f, **{k: w[k] for k in ("place", "daytime", "role", "sound", "people") if w.get(k) is not None})[
                    0
                ]
            }
        for i in w.get("ids") or []:
            s[int(i)] = 3.0
        asked.append(s)
        found.update({k: max(found.get(k, 0), 0.2) for k in s})
    ban = {int(i) for i in p.get("exclude_ids") or []}
    no = [x.lower() for x in p.get("exclude_places") or []]
    info = table(found)
    st = STYLES[p["style"]]
    info = {
        k: r
        for k, r in info.items()
        if k not in ban
        and not any(x in ((r["place"] or "") + " " + (r["country"] or "")).lower() for x in no)
        and not (r["quality"] is not None and r["quality"] < 0.28)
    }
    shape = [
        k for k, r in info.items() if ((r["height"] or 0) > (r["width"] or 0)) == tall or ASPECTS[p["aspect"]][0] == ASPECTS[p["aspect"]][1]
    ]
    if len(shape) >= 8:
        info = {k: info[k] for k in shape}
    elif len(info) > len(shape):
        notes.append("Too few clips are filmed in this shape, so some will need a crop in Resolve.")
    value = lambda k: (
        found[k] * 0.6
        + st["cine"] * (info[k]["cinematic"] or 0.3) * 0.5
        + (info[k]["quality"] or 0.3) * 0.3
        + st["people"] * 0.2 * bool(info[k]["people"])
        + max([s.get(k, 0) for s in asked], default=0)
    )
    order = sorted(info, key=lambda k: -value(k))
    per, keep = {}, []
    for k in order:  # several scenes of one recording would crowd out other clips
        a = info[k]["asset_id"]
        per[a] = per.get(a, 0) + 1
        if per[a] <= 2:
            keep.append(k)
    keep = keep[:size]
    {k: v for k, v in f.items() if k != "complete"}
    unread = (
        core.db()
        .execute(
            "SELECT count(*) FROM assets a WHERE a.kind='video' AND a.missing=0 AND a.caption_v=0 AND a.duration>=1"
            + (" AND (a.country LIKE ? OR a.place LIKE ?)" if p.get("place") else "")
            + (" AND a.day>=?" if p.get("date_from") else "")
            + (" AND a.day<=?" if p.get("date_to") else ""),
            [
                *([f"%{p['place']}%"] * 2 if p.get("place") else []),
                *([p["date_from"]] if p.get("date_from") else []),
                *([p["date_to"]] if p.get("date_to") else []),
            ],
        )
        .fetchone()[0]
    )
    if unread:
        notes.append(f"{unread} more videos match the place and dates but are not read yet, so they could not be used.")
    return keep, info, found, asked, notes


# ---- putting them together ----


def fit(k, x, slot, m, st, r0):
    """Best starting points of clip x for one slot, each with a score and the reason."""
    a, b = slot["start"], slot["end"]
    l = b - a
    if x.room() < l - 0.001:
        return []
    sec = slot["section"]
    need = NEED[sec["name"]]
    base = (
        0.35 * st["cine"] * x.cine
        + 0.22 * x.q
        + 0.3 * x.base
        + (0.16 if x.roles & set(need["roles"]) else 0)
        + (0.05 if x.r["shot"] in need["shot"] else 0)
        + st["people"] * (0.12 if x.people else 0) * (1.6 if sec["name"] in ("breakdown", "calm", "developing") else 0.6)
        + st["feel"] * 0.2 * x.feel
    )
    if slot["last"]:
        base += 0.22 * bool(x.roles & {"closing", "reflection"}) + 0.12 * (x.day > 0) + 0.1 * x.cine
    elif slot["pos"] < 0.6 and x.day == 2:
        base -= 0.08
    if slot["first"]:
        base += 0.12 * bool(x.roles & {"establishing", "opening_hook"}) + 0.1 * x.cine
    for w in slot["wishes"]:
        base += 0.75 * x.wish.get(w, 0)
    base -= 0.6 * max([x.wish.get(w, 0) for w in slot.get("later", ())], default=0)  # asked for at another place in the video, so it waits
    acc = (
        [
            (e["time"] - r0 - a, "accent", e["strength"])
            for e in m["accents"]
            if 0.35 < e["time"] - r0 - a < l - 0.25 and e["strength"] > 0.5
        ]
        + [(p["start"] - r0 - a, "pause", 0.8) for p in m["pauses"] if 0 < p["start"] - r0 - a < l]
        + [(s["start"] - r0 - a, "section", 0.9) for s in m["sections"] if 0.3 < s["start"] - r0 - a < l - 0.3]
    )
    starts = {r3(x.lo + (x.room() - l) * i / 14): None for i in range(15)} if x.room() - l > 0.05 else {r3(x.lo): None}
    for t0, t1, _ in x.best:
        starts.setdefault(r3(np.clip(t0, x.lo, x.hi - l)))
    for n in x.anchors:
        for off, kind, power in acc:
            q = n["t"] - off
            if x.lo <= q <= x.hi - l and n["confidence"] >= anchors.SURE and anchors.FITS[n["kind"]].get(kind, 0) >= 0.5:
                starts[r3(q)] = (n, off, kind, power)
        if n["kind"] == "movement_end" and x.lo <= n["t"] + 0.35 - l <= x.hi - l:
            starts.setdefault(r3(n["t"] + 0.35 - l))
    out = []
    for q, tie in starts.items():
        s, z = base, q + l
        why = []
        s += 0.12 * max([c * max(0, min(z, t1) - max(q, t0)) / l for t0, t1, c in x.best], default=0)
        if x.trace:
            s -= 0.28 * st["motion"] * abs(x.trace.energy(q, z) - slot["energy"]) + 0.1 * min(
                1, float(np.abs(np.diff(x.trace.vx[x.trace.span(q, z)])).mean()) * 25
            )
        for n in x.anchors:
            if n["kind"] in VIEW and n["confidence"] >= 0.5:
                if q - 0.1 < n["t"] < q + 0.45:
                    s -= 0.1
                elif z - 0.8 < n["t"] < z + 0.15:
                    s -= 0.3  # never leave just as something appears
                elif q < n["t"] < z:
                    s += 0.08
            if n["kind"] == "movement_end" and z - 0.9 < n["t"] < z - 0.1:
                s += 0.07
                why.append("the camera settles before the cut")
        for t0, t1 in x.said:
            if t0 + 0.15 < q < t1 - 0.15 or t0 + 0.15 < z < t1 - 0.15:
                s -= 0.22  # do not cut into a sentence
        if tie:
            n, off, kind, power = tie
            s += 0.3 * anchors.FITS[n["kind"]][kind] * n["confidence"] * power
        out.append((s, q, tie, why))
    out.sort(key=lambda o: -o[0])
    keep = []
    for o in out:
        if all(abs(o[1] - k[1]) > 0.5 for k in keep):
            keep.append(o)
        if len(keep) == 2:
            break
    return keep


def pair(x, z, y, q, st, slot):
    """How well a cut from clip x (leaving at z) to clip y (entering at q) works."""
    s, why = 0, []
    if x.trace and y.trace:
        e, f = x.trace.edge(z, -1), y.trace.edge(q, 1)
        if min(abs(e["vx"]), abs(f["vx"])) > 0.1:
            same = e["vx"] * f["vx"] > 0
            s += 0.1 if same else -0.2
            why.append("movement carries on in the same direction") if same else None
        c = float(np.abs(e["color"] - f["color"]).mean())
        s -= 0.5 * max(0, c - 0.16) * (0.4 if slot["cut_on"] in ("section", "climax", "drop") else 1)
        s += 0.05 * (c < 0.07)
        why.append("matching colors") if c < 0.07 else None
        g = np.corrcoef(e["grid"].mean(2).ravel(), f["grid"].mean(2).ravel())[0, 1]
        if g > 0.75:
            s += 0.04
            why.append("similar shapes in the frame")
    v = float(x.look @ y.look) if x.look is not None and y.look is not None else 0
    s -= 0.5 if v > 0.8 else 0.22 if v > 0.68 else 0
    if x.env == y.env:
        s -= 0.1
    if x.shape == y.shape:
        s -= 0.05
    elif y.shape == x.shape + 1 and x.r["event_id"] == y.r["event_id"]:
        s += 0.09
        why.append("goes from wide to closer in the same place")
    if x.people != y.people:
        s += 0.05
    if x.r["event_id"] == y.r["event_id"]:
        s += 0.03
    if y.r["created"] and x.r["created"] and y.r["created"] < x.r["created"]:
        s -= 0.16 * st["chrono"]
    if y.day < x.day:
        s -= 0.13
    elif y.day > x.day:
        s += 0.03
    return s, why


def pick_hits(hits, clips, g, st, busy, wishes, ban=()):
    """The biggest musical moments choose first, so the strongest footage is saved for them."""
    out, used = [], set(ban)
    for h in hits:
        at = h["at"]
        if any(a - 0.05 < at < b + 0.05 for a, b in busy):
            continue
        lead = [(t, w) for t, w, _ in g if 1.1 <= at - t <= 4.2]
        hold = [(t, w) for t, w, _ in g if 1.7 <= t - at <= 5]
        best = None
        for x in clips.values():
            if x.asset in used or not x.trace:
                continue
            for n in x.anchors:
                f = anchors.FITS[n["kind"]].get(h["kind"], 0)
                if f < 0.6 or n["confidence"] < anchors.SURE:
                    continue
                b, a = n["t"] - x.lo, x.hi - n["t"]
                L = [
                    (w * 0.12 - abs(at - t - 2.4) * 0.09, t) for t, w in lead if at - t <= b and not any(p < at and t < q for p, q in busy)
                ]
                R = [(w * 0.12 - abs(t - at - 3) * 0.06, t) for t, w in hold if t - at <= a and not any(p < t and at < q for p, q in busy)]
                if not L or not R:
                    continue
                l, r = max(L), max(R)
                s = (
                    0.5 * f * n["confidence"]
                    + 0.4 * x.cine
                    + 0.15 * x.q
                    - 0.25 * min(1, n["plus_minus"])
                    + l[0]
                    + r[0]
                    + 0.7 * max([x.wish.get(i, 0) for i, w in enumerate(wishes) if w["_where"] == "climax"], default=0)
                    + 0.1 * x.base
                )
                if n["kind"] in ("reveal", "obstruction_clear"):
                    s += 0.08
                if best is None or s > best[0]:
                    best = (s, x, n, l[1], r[1])
        if best is None:
            h["missed"] = True
            continue
        _, x, n, a, b = best
        used.add(x.asset)
        busy.append((a, b))
        out.append(dict(start=a, end=b, id=x.id, clip_in=n["t"] - (at - a), hit=h, anchor=n))
    return out


def pick_edge(last, clips, g, m, st, r0, dur, wishes, cap, busy, ban):
    """The closing shot (and an opening somebody asked for) is chosen early, so it gets the right clip and enough time."""
    best = None
    full = st["slow"] * (0.95 if last else 0.85)
    for t, w, kind in g:
        l = dur - t if last else t
        if not 2 <= l <= 7.5 or any(a < (dur if last else t) - 0.01 and (t if last else 0) < b - 0.01 for a, b in busy):
            continue
        a, b = (t, dur) if last else (0.0, t)
        s = dict(
            start=a,
            end=b,
            first=not last,
            last=last,
            pos=a / dur,
            section=section_at(m, r0 + a + 0.05),
            energy=energy(m, r0 + a, r0 + b),
            cut_on=kind,
        )
        s["wishes"] = [j for j, q in enumerate(wishes) if q["_where"] == ("ending" if last else "opening")]
        for x in clips.values():
            if x.asset in ban:
                continue
            for o in fit(x.id, x, s, m, st, r0)[:1]:
                v = o[0] + 0.3 * w - 0.35 * abs(math.log(l / full))
                if best is None or v > best[0]:
                    best = (v, dict(start=a, end=b, id=x.id, clip_in=o[1], tie=o[2], notes=o[3]))
    return best and best[1]


def where(w, slot, dur):
    a, b = slot["start"], slot["end"]
    mid = (a + b) / 2
    if w.get("from") is not None or w.get("to") is not None:
        return (w.get("from") or 0) <= mid <= (w.get("to") or dur)
    k = w["_where"]
    return dict(
        opening=slot["first"] or b <= dur * 0.16,
        middle=0.3 * dur <= mid <= 0.72 * dur,
        ending=slot["last"] or a >= dur * 0.88,
        climax=bool(slot.get("hit")),
        any=True,
    )[k]


def place_word(w):
    t = str(w.get("where") or "any").lower()
    return next(
        (
            k
            for k, v in dict(
                opening="open|start|begin|intro|first",
                ending="end|clos|finish|last|outro|final",
                middle="middle|centre|center|between",
                climax="climax|peak|crescendo|drop|reveal|biggest",
            ).items()
            if re.search(v, t)
        ),
        "any",
    )


def read_brief(text):
    """Plain words to wishes, for the app window. An assistant sends wishes directly instead."""
    out = []
    for part in re.split(r"[.;,\n]+|\band then\b|\band (?=finish|end|include|start|open|close)", text or ""):
        part = part.strip()
        w = place_word(dict(where=part))
        q = re.sub(
            r"(?i)\b(use|my|make|build|include|put|show|want|with|the|a|an|in|at|to|of|and|then|it|is|be|something|footage|videos?|only|start|begin|open(?:ing)?|end(?:ing)?|finish|close|closing|middle|climax|peak|crescendo|drop|biggest|first|last|music|reveal|sequence)\b",
            " ",
            part,
        )
        q = " ".join(q.split())
        if len(q) > 2:
            out.append(dict(where=w, query=q))
    return out


def assemble(p, m, clips, wishes, fixed, say=lambda s: None):
    """fixed: shots that must stay. Everything else is planned around them. Returns shots and notes."""
    dur, r0, st = p["duration"], p["music_start"], STYLES[p["style"]]
    g = grid(m, r0, dur)
    notes = []
    room = sorted((x.room() for x in clips.values()), reverse=True)
    cap0 = float(np.clip(room[max(0, min(len(room) - 1, int(len(room) * 0.3)))] if room else 3, 1.2, 7.5))
    pace = lambda t: next((q["pace"] for q in p.get("paces") or [] if q["from"] <= t <= q["to"]), 1.0)
    used0 = {core.db().execute("SELECT asset_id FROM segments WHERE id=?", (f["id"],)).fetchone()[0] for f in fixed}
    want = lambda t, n: float(
        np.clip(st["slow"] * (st["fast"] / st["slow"]) ** energy(m, r0 + max(0, t - 0.7), r0 + t + 0.7) * pace(t), 0.55, 8)
    )
    for tries in range(8):
        cap, plain = (
            cap0 * (1, 1, 0.8, 0.65, 0.55, 0.45, 0.4, 1)[tries],
            tries == 7,
        )  # last try: very little footage, so nothing is saved for later
        t = [0.0, *p.get("cut_times", ())]
        quick = [
            dict(start=a, end=b, free=True)
            for a, b in zip(t, t[1:])
            if not any(f["start"] < b - 0.01 and f["end"] > a + 0.01 for f in fixed)
        ]  # cuts somebody asked for exactly
        busy = [(f["start"], f["end"]) for f in [*fixed, *quick]]
        hits = [dict(h) for h in turning_points(m, r0, dur)]
        edges = []
        for last in (True, False):
            if (
                plain
                or any(b >= dur - 0.05 if last else a <= 0.05 for a, b in busy)
                or dur < 9
                or not last
                and not any(w["_where"] == "opening" for w in wishes)
            ):
                continue
            e = pick_edge(
                last,
                clips,
                g,
                m,
                st,
                r0,
                dur,
                wishes,
                cap,
                busy + [(h["at"] - 1.8, h["at"] + 2.2) for h in hits],
                used0
                | {clips[x["id"]].asset for x in edges}
                | (
                    {
                        k.asset
                        for k in clips.values()
                        if any(
                            k.wish.get(i, 0) > 0.8
                            for i, w in enumerate(wishes)
                            if w["_where"] not in ("any", "ending" if last else "opening") and w.get("query")
                        )
                        and not any(
                            k.wish.get(i, 0) > 0.8 for i, w in enumerate(wishes) if w["_where"] == ("ending" if last else "opening")
                        )
                    }
                ),
            )
            if e:
                edges.append(e)
                busy.append((e["start"], e["end"]))
        placed = edges if plain else edges + pick_hits(hits, clips, g, st, busy, wishes, used0 | {clips[x["id"]].asset for x in edges})
        spans = sorted([dict(f, keep=True) for f in fixed] + placed + quick, key=lambda s: s["start"])
        slots, t, ok = [], 0.0, True
        kinds = {round(x[0], 3): x[2] for x in g}
        bars = [x for x in g]
        for f in [*spans, None]:
            b = f["start"] if f else dur
            if b - t > 0.04:
                if b - t < 0.5:  # too small for a shot: give it to the neighbor
                    if f and not f.get("keep") and "clip_in" in f:
                        f["clip_in"] -= b - t
                        f["start"] = t
                    elif slots and slots[-1].get("free"):
                        slots[-1]["end"] = b
                    else:
                        ok = False
                else:
                    c = cuts(bars, t, b, want, cap)
                    if not c:
                        ok = False
                        break
                    slots += [dict(start=u[0], end=v[0], free=True) for u, v in zip(c, c[1:])]
            if f:
                slots.append(f)
                t = f["end"]
        if not ok:
            continue
        for i, s in enumerate(slots):
            s.update(
                first=i == 0,
                last=i == len(slots) - 1,
                pos=s["start"] / dur,
                section=section_at(m, r0 + s["start"] + 0.05),
                energy=energy(m, r0 + s["start"], r0 + s["end"]),
                cut_on=kinds.get(round(s["start"], 3), "start" if i == 0 else "free"),
            )
            s["wishes"] = [j for j, w in enumerate(wishes) if where(w, s, dur)]
            s["later"] = [j for j, w in enumerate(wishes) if j not in s["wishes"] and (w.get("query") or w.get("ids"))]
        taken = {x["id"] for x in spans if "id" in x}
        reserved = {clips[i].asset for i in taken if i in clips} | used0
        beams = [(0.0, [])]
        stuck = None
        for i, s in enumerate(slots):
            if not s.get("free"):
                beams = [(v, h + [(s["id"], s["clip_in"], s.get("tie"), s.get("notes") or [])]) for v, h in beams]
                continue
            opts = [(o, x) for k, x in clips.items() if x.asset not in reserved for o in fit(k, x, s, m, st, r0)]
            opts.sort(key=lambda o: -o[0][0])
            opts = opts[:22]
            new = []
            for v, h in beams:
                n = 0
                for (sc, q, tie, why), x in opts:
                    prev = [clips[k].asset for k, *_ in h if k in clips]
                    if x.asset in prev:
                        continue
                    a = v + sc
                    if h and h[-1][0] in clips:
                        y = clips[h[-1][0]]
                        a += pair(y, h[-1][1] + slots[i - 1]["end"] - slots[i - 1]["start"], x, q, st, s)[0]
                    if i + 1 < len(slots) and not slots[i + 1].get("free") and slots[i + 1]["id"] in clips:
                        a += pair(x, q + s["end"] - s["start"], clips[slots[i + 1]["id"]], slots[i + 1]["clip_in"], st, slots[i + 1])[0]
                    near = [clips[k] for k, *_ in h[-8:] if k in clips]
                    a -= (
                        0.3 * any(x.look is not None and y.look is not None and float(x.look @ y.look) > 0.84 for y in near)
                        + 0.06 * max(0, sum(y.env == x.env for y in near[-4:]) - 1)
                        + 0.04 * max(0, sum(y.r["event_id"] == x.r["event_id"] for y in near) - 3)
                    )
                    new.append((a, h + [(x.id, q, tie, why)]))
                    n += 1
                    if n >= 12:
                        break
            if not new:
                stuck = i
                break
            new.sort(key=lambda b: -b[0])
            seen, beams = set(), []
            for b in new:
                key = (b[1][-1][0], frozenset(k for k, *_ in b[1]))
                if key not in seen:
                    seen.add(key)
                    beams.append(b)
                if len(beams) >= 36:
                    break
        if stuck is None:
            return slots, beams[0][1], hits, notes
    if stuck is not None and beams and beams[0][1]:  # not enough footage: stop early and say so, never fill with stills or repeats
        n = stuck
        end = slots[n - 1]["end"]
        notes.append(
            f"Not enough different footage: the sequence stops at {end:.1f} s of {dur:.1f} s. Read more clips from this place, widen the search, or choose a shorter part of the song."
        )
        slots[n - 1]["last"] = True
        return slots[:n], beams[0][1], hits, notes
    raise ValueError("There is not enough read footage for this. Read more videos from this place first, or widen the search.")


def sound_advice(x, a, b, slot, m, r0, on):
    if not on:
        return dict(
            use="mute",
            db=-60,
            note="Muted: only the song plays."
            + (" There is clear talking here, if you ever want it." if any(t0 < b and t1 > a for t0, t1 in x.talk) else ""),
        )
    here = [s for s in x.sounds if s["end"] > a and s["start"] < b]
    best = max(here, key=lambda s: s["conf"], default=None)
    says = any(t0 < b and t1 > a for t0, t1 in x.said)
    bad = []
    if any(s["name"].startswith("wind") and s["conf"] > 0.6 for s in here):
        bad.append("wind noise")
    if (x.audio.get("clipping") or 0) > 0.002:
        bad.append("distortion")
    if any(s["name"] in ("music", "singing") and s["conf"] > 0.55 for s in here):
        bad.append("music in the background")
    if not says and any(s["name"] in ("speech", "babble", "conversation") and s["conf"] > 0.6 for s in here):
        bad.append("unclear talking")
    quiet = (
        slot["energy"] < 0.4
        or slot["first"]
        or slot["last"]
        or any(p["start"] - r0 < slot["end"] and p["end"] - r0 > slot["start"] for p in m["pauses"])
    )
    nice = next((s for s in sorted(here, key=lambda s: -s["conf"]) if s["name"] in NICE and s["conf"] >= 0.55), None)
    if x.audio.get("silent") or not x.audio:
        return dict(use="none", db=-60, note="No usable sound")
    if says and not bad:
        return dict(use="speech", db=-6, note="Clear speech. The music steps back 10 dB here, unless this is its big moment.", duck=-10)
    if bad:
        return dict(use="mute", db=-60, note="Muted for now: " + ", ".join(bad))
    if nice and quiet:
        return dict(
            use="feature",
            db=-12,
            note=f"Let the {core.plain(nice['name'])} be heard. The music steps back 5 dB, unless this is its big moment. For a J-cut, start this sound half a second before the picture.",
            duck=-5,
        )
    return dict(use="bed", db=-24, note=f"Quiet background{': ' + core.plain(best['name']) if best else ''}")


def describe(p, m, clips, slots, picks, hits):
    """The finished list, with a reason for every choice."""
    r0, st, out = p["music_start"], STYLES[p["style"]], []
    for i, (s, (k, q, tie, why)) in enumerate(zip(slots, picks)):
        x = clips[k]
        l = s["end"] - s["start"]
        q = float(q)
        sec = s["section"]
        reason, sync = list(why), None
        h, n = s.get("hit"), s.get("anchor")
        if s.get("keep") and s.get("shot"):
            d = dict(s["shot"], n=i + 1, start=r3(s["start"]), end=r3(s["end"]))
            out.append(d)
            continue
        if h:
            reason.insert(0, f"{n['why']} right on the {'peak' if h['kind'] == 'climax' else 'drop'} of the song")
            sync = dict(
                music=h["kind"],
                music_time=r3(r0 + h["at"]),
                at=r3(h["at"]),
                visual=n["kind"],
                clip_time=n["t"],
                confidence=r2(min(n["confidence"], h["confidence"])),
                plus_minus=r2(math.hypot(n["plus_minus"], h["plus_minus"])),
            )
        elif tie:
            n, off, kind, power = tie
            sync = dict(
                music=kind,
                music_time=r3(r0 + s["start"] + off),
                at=r3(s["start"] + off),
                visual=n["kind"],
                clip_time=n["t"],
                confidence=r2(n["confidence"] * 0.9),
                plus_minus=n["plus_minus"],
            )
            reason.insert(0, f"{n['why']} on a musical {kind}")
        elif s["cut_on"] in ("climax", "drop"):
            reason.insert(0, f"cuts to a new view on the {s['cut_on']}")
        if i:
            e = pair(clips[picks[i - 1][0]], picks[i - 1][1] + slots[i - 1]["end"] - slots[i - 1]["start"], x, q, st, s)[1]
            reason += e
        hit = x.roles & set(NEED[sec["name"]]["roles"])
        reason.append(f"{core.plain(sorted(hit)[0])} for the {sec['name']}") if hit else None
        for w in s["wishes"]:
            if x.wish.get(w, 0) > 0.45:
                reason.insert(0, "fits what was asked: " + str(p["wishes"][w].get("query") or p["wishes"][w].get("where") or "clip")[:60])
                break
        trans = "cut"
        if i and clips[picks[i - 1][0]].trace and x.trace:
            e, f = clips[picks[i - 1][0]].trace.edge(picks[i - 1][1] + slots[i - 1]["end"] - slots[i - 1]["start"], -1), x.trace.edge(q, 1)
            if min(abs(e["vx"]), abs(f["vx"])) > 0.7 and e["vx"] * f["vx"] > 0:
                trans = "cut; the fast pans can hide it"
        if s["last"]:
            trans += "; consider a one-second fade out at the end"
        out.append(
            dict(
                n=i + 1,
                start=r3(s["start"]),
                end=r3(s["end"]),
                id=k,
                asset=x.asset,
                clip_in=r3(q),
                clip_out=r3(q + l),
                clip_seconds=r2(x.r["duration"]),
                handles=[r2(q), r2(x.r["duration"] - q - l)],
                description=x.r["description"],
                place=", ".join(filter(None, [x.r["place"], x.r["country"]])),
                date=x.r["aday"],
                section=sec["name"],
                cut_on=s["cut_on"],
                sync=sync,
                why="; ".join(dict.fromkeys(reason)) or "good quality and variety",
                transition=trans,
                audio=sound_advice(x, q, q + l, s, m, r0, p.get("clip_sound")),
                locked=False,
                **(
                    {"review": "Filmed in another shape: check the crop"}
                    if x.tall != (ASPECTS[p["aspect"]][1] > ASPECTS[p["aspect"]][0]) and p["aspect"] != "1:1"
                    else {}
                ),
            )
        )
    return out


def check(p, m, shots):
    """Everything that must be true before a sequence may be shown or exported."""
    bad, warn, t, seen = [], [], 0.0, {}
    c = core.db()
    for s in shots:
        r = c.execute(
            "SELECT a.kind,a.duration,a.missing,a.id FROM segments g JOIN assets a ON a.id=g.asset_id WHERE g.id=?", (s["id"],)
        ).fetchone()
        n = f"Shot {s['n']}"
        if not r or r["missing"]:
            bad.append(f"{n}: the clip is no longer in the library")
            continue
        if r["kind"] != "video":
            bad.append(f"{n}: this is a photo")
        if abs(s["start"] - t) > 0.002:
            bad.append(f"{n}: {'gap' if s['start'] > t else 'overlap'} at {t:.2f} s")
        if s["clip_in"] < -0.001 or s["clip_out"] > r["duration"] + 0.001:
            bad.append(f"{n}: runs past the end of its recording")
        if not 0.25 <= s.get("speed", 1) <= 4:
            bad.append(f"{n}: speed must be between 0.25 and 4")
        q = s.get("frame")
        if q:
            a = math.radians(abs(q.get("turn", 0)))
            need = math.cos(a) + math.sin(a) * 16 / 9
            if not need <= q.get("zoom", 1) <= 2:
                bad.append(f"{n}: the zoom must be between {need:.2f} and 2 for this turn")
        if abs((s["clip_out"] - s["clip_in"]) - (s["end"] - s["start"]) * s.get("speed", 1)) > 0.003:
            bad.append(f"{n}: the length does not match the speed")
        tr = anchors.trace(s["id"])
        if tr and tr.frozen(s["clip_in"], s["clip_out"]) > 0.7:
            bad.append(f"{n}: the picture stands completely still (a photo or freeze frame)")
        for a, b, k in seen.get(r["id"], []):
            (bad if a < s["clip_out"] and b > s["clip_in"] else warn).append(
                f"{n}: {'repeats' if a < s['clip_out'] and b > s['clip_in'] else 'comes from the same recording as'} shot {k}"
            )
        seen.setdefault(r["id"], []).append((s["clip_in"], s["clip_out"], s["n"]))
        t = s["end"]
    if shots and t < p["duration"] - 0.01:
        warn.append(f"Ends at {t:.1f} s, {p['duration'] - t:.1f} s before the chosen length")
    if p["music_start"] + t > m["seconds"] + 0.05:
        bad.append("Longer than the song")
    return dict(
        ok=not bad, problems=bad, warnings=warn, photos=0 if not any("photo" in b for b in bad) else 1, shots=len(shots), seconds=r2(t)
    )


def settle(p, m):
    """Fills in what was left open and checks the rest."""
    p = dict(p)
    p["style"] = re.sub(r"\W+", "_", str(p.get("style") or "cinematic_travel").strip().lower())
    if p["style"] not in STYLES:
        raise ValueError("Styles: " + ", ".join(STYLES))
    p["aspect"] = p.get("aspect") or "9:16"
    if p["aspect"] not in ASPECTS:
        raise ValueError("Shapes: " + ", ".join(ASPECTS))
    a = float(p.get("music_start") or 0)
    left = m["seconds"] - a
    d = float(p.get("duration") or 0)
    if a < 0 or left < 3:
        raise ValueError("The music start is outside the song")
    if not d:
        d = min(left, m["ending"]["time"] + 0.8 - a if m["ending"]["time"] > a + 3 else left)
    if not 3 <= d <= 600:
        raise ValueError("Pick a length between 3 seconds and 10 minutes")
    if d > left + 0.05:
        raise ValueError(f"Only {left:.0f} s of the song are left from there")
    d = min(d, left)
    ends = [
        t - a for t in (*m["phrases"], *(s["start"] for s in m["sections"]), *(b for b in m["bars"])) if abs(t - a - d) < 1.0
    ]  # finish where the music breathes
    if ends and not p.get("exact") and d < left - 1.2:
        d = min(ends, key=lambda t: abs(t - d))
    t = sorted({r3(x) for x in p.get("cut_times") or ()})
    p["cut_times"] = t
    if t and (t[-1] > d - 2 or any(y - x < 0.3 for x, y in zip([0, *t], t))):
        raise ValueError("Exact cuts need at least 0.3 seconds between them and must end 2 seconds before the video does")
    p["music_start"], p["duration"] = r3(a), r3(d)
    w = p.get("wishes") or []
    if p.get("brief") and not w:
        w = read_brief(p["brief"])
    p["wishes"] = [dict(x, _where=place_word(x)) for x in w][:12]
    return p


def suggest_start(m, d):
    """The part of the song with the best story: a quieter beginning, a peak at about two thirds, and a musical edge at both ends."""
    if not d or d >= m["seconds"] - 1:
        return 0.0
    best = (0, 0.0)
    for a in sorted({0.0, *(s["start"] for s in m["sections"]), *m["phrases"]}):
        if a + d > m["seconds"] + 0.05:
            continue
        s = (
            max([c["score"] * (1 - abs((c["time"] - a) / d - 0.62)) for c in m["climaxes"] if a + 2 < c["time"] < a + d - 2], default=0)
            + 0.3 * (energy(m, a + d * 0.5, a + d * 0.75) - energy(m, a, a + d * 0.15))
            + (0.12 if any(abs(a + d - x["start"]) < 1 for x in m["sections"]) or a + d > m["seconds"] - 2 else 0)
        )
        if s > best[0] + 1e-6:
            best = (s, a)
    return best[1]


def make(p, worker, say=lambda m: None, fixed=(), ban=(), base=None, note=""):
    """The whole job: song, shortlist, close reading, plan, checks. Saved as a new version; older ones stay."""
    t0 = time.time()
    say("Listening to the song")
    m = music.get(p["music"])
    p = dict(p, music=m["path"])
    if p.get("music_start") in (None, "auto"):
        p["music_start"] = suggest_start(m, float(p.get("duration") or 0))
    p = settle(p, m) if base is None else p
    t1 = time.time()
    say("Choosing footage")
    st = STYLES[p["style"]]
    about = p["duration"] / (st["slow"] * 0.4 + st["fast"] * 0.6)
    ids, info, found, asked, notes = pool(
        dict(p, exclude_ids=[*(p.get("exclude_ids") or []), *ban]), p["wishes"], int(np.clip(about * 3 + 14, 24, 110)), say
    )
    keep = [f["id"] for f in fixed]
    ref = anchors.refine([*ids, *keep], worker, say)
    t2 = time.time()
    say("Matching pictures to the music")
    extra = table([k for k in keep if k not in info])
    clips, still = {}, []
    for k in [*ids, *keep]:
        if k in ref["failed"]:
            continue
        x = Clip(info.get(k) or extra[k], found.get(k, 0.3))
        if x.trace and x.trace.frozen() > 0.7:
            still.append(k)
            continue
        x.wish = {i: s[k] for i, s in enumerate(asked) if k in s}
        x.talk = x.said
        clips[k] = x
        if not p.get("clip_sound"):
            x.said = []  # nobody hears the talking, so cuts may fall inside a sentence
    if still:
        notes.append(f"{len(still)} {'clip was' if len(still) == 1 else 'clips were'} left out because the picture stands still.")
    if not clips and ref["failed"]:
        raise RuntimeError("No clip could be opened: " + next(iter(ref["failed"].values())))
    if not clips:
        raise ValueError("No read videos match. Read some videos from this place first, or widen the search.")
    slots, picks, hits, more = assemble(p, m, clips, p["wishes"], [dict(f) for f in fixed], say)
    if base is not None and (
        {f["id"] for f in fixed} - {k[0] for k in picks} or slots[-1]["end"] < load(p["project"], base)["check"]["seconds"] - 0.05
    ):
        raise ValueError("No other read clip fits there, so nothing was changed. Read more clips from this place, or allow more places.")
    shots = describe(p, m, clips, slots, picks, hits)
    res = check(p, m, shots)
    missed = [h for h in hits if h.get("missed") and h["at"] < shots[-1]["end"]]
    for h in missed:
        notes.append(
            f"No shortlisted clip has a clear enough moment for the {h['kind']} at {h['at']:.1f} s, so only a normal cut may fall near it."
        )
    if ref["failed"]:
        notes.append(f"{len(ref['failed'])} clips could not be opened and were left out.")
    for i, w in enumerate(p["wishes"]):
        if not any(c.wish.get(i, 0) > 0.45 and any(s["id"] == k for s in shots) for k, c in clips.items()):
            notes.append(f"Nothing used for: {w.get('query') or w.get('where')}. No close match among the read clips.")
    d = dict(
        settings={k: v for k, v in p.items()},
        song=m["id"],
        shots=shots,
        check=res,
        notes=[*dict.fromkeys(notes + more)],
        timing=dict(song=r2(t1 - t0), reading=r2(t2 - t1), planning=r2(time.time() - t2), clips_read=ref["read"], shortlist=len(clips)),
    )
    return store(
        p["project"],
        d,
        note
        or (
            ("New plan" if any(n["project"] == p["project"] for n in names()) else "First version")
            if base is None
            else f"From version {base}"
        ),
    )


def store(project, d, note):
    c = core.db()
    v = (c.execute("SELECT max(version) FROM sequences WHERE project=?", (project,)).fetchone()[0] or 0) + 1
    c.execute(
        "INSERT INTO sequences(project,version,made,note,data) VALUES(?,?,?,?,?)",
        (project, v, time.time(), note[:300], json.dumps(d, ensure_ascii=False, separators=(",", ":"))),
    )
    c.commit()
    return load(project, v)


def load(project, version=None):
    r = (
        core.db()
        .execute(
            "SELECT * FROM sequences WHERE project=? AND (? IS NULL OR version=?) ORDER BY version DESC LIMIT 1",
            (project, version, version),
        )
        .fetchone()
    )
    if not r:
        raise KeyError("No such sequence")
    return dict(json.loads(r["data"]), project=project, version=r["version"], note=r["note"], made=r["made"])


def names():
    return [
        dict(project=r[0], versions=r[1], latest=r[2])
        for r in core.db().execute("SELECT project,count(*),max(version) FROM sequences GROUP BY project ORDER BY max(made) DESC LIMIT 50")
    ]


def song(d):
    r = core.db().execute("SELECT * FROM music WHERE id=?", (d["song"],)).fetchone()
    return dict(json.loads(r["data"]), id=r["id"], path=r["path"])


def revise(
    project, worker, say=lambda m: None, version=None, lock=(), unlock=(), replace=(), redo=None, exclude_places=(), exclude_ids=(), note=""
):
    """Changes only what is named. Every other shot stays exactly where it is. Makes a new version."""
    d = load(project, version)
    p, shots = dict(d["settings"]), [dict(s) for s in d["shots"]]
    every = {s["n"] for s in shots}
    for s in shots:
        if s["n"] in lock:
            s["locked"] = True
        if s["n"] in unlock:
            s["locked"] = False
    drop, wishes, ban = set(), [], []
    gone = [str(x).lower() for x in exclude_places]
    for r in replace:
        r = dict(shot=r) if isinstance(r, int) else dict(r)
        n = int(r.pop("shot"))
        if n not in every:
            raise ValueError(f"There is no shot {n}")
        s = shots[n - 1]
        drop.add(n)
        ban.append(s["id"])
        if r:
            wishes.append(dict({"where": "any", **r}, **{"from": s["start"] - 0.01, "to": s["end"] + 0.01}))
    if redo:
        a, b = float(redo.get("from") or 0), float(redo.get("to") or p["duration"])
        drop |= {s["n"] for s in shots if s["end"] > a + 0.05 and s["start"] < b - 0.05}
        if redo.get("energy"):
            p["paces"] = [*(p.get("paces") or []), {"from": a, "to": b, "pace": 0.62 if redo["energy"] == "more" else 1.5}][-6:]
            p["paces"].reverse()
        w = {k: redo[k] for k in ("query", "people", "role", "daytime", "place") if redo.get(k) is not None}
        if redo.get("emotional"):
            w["role"] = ["emotional", "human_moment", "reflection", "closing"]
        if w:
            wishes.append(dict(w, where="any", **{"from": a, "to": b}))
        firm = list(ban)
        if redo.get("fresh", True):
            ban += [s["id"] for s in shots if s["n"] in drop]
    drop |= {s["n"] for s in shots if s["id"] in set(map(int, exclude_ids)) or any(x in s["place"].lower() for x in gone)}
    stuck = sorted(s["n"] for s in shots if s["locked"] and s["n"] in drop)
    if stuck and (replace and any((r if isinstance(r, int) else r["shot"]) in stuck for r in replace)):
        raise ValueError(f"Shot {stuck[0]} is locked. Unlock it first.")
    drop -= set(stuck)
    p["exclude_places"] = [*(p.get("exclude_places") or []), *exclude_places]
    p["exclude_ids"] = [*(p.get("exclude_ids") or []), *map(int, exclude_ids)]
    if not drop:
        if stuck:
            raise ValueError(f"Shot {stuck[0]} is locked. Unlock it first.")
        if set(lock) | set(unlock):
            return store(project, dict(d, shots=shots), note or "Locks changed")
        raise ValueError("Nothing to change. Name shots to replace, a part to redo, or a place to leave out.")
    old = p["wishes"]
    p["wishes"] = [dict(w, _where=place_word(w)) for w in wishes] + [w for w in old if w.get("from") is None][:10]
    fixed = [dict(start=s["start"], end=s["end"], id=s["id"], clip_in=s["clip_in"], shot=s) for s in shots if s["n"] not in drop]
    told = f". Kept because locked: {', '.join('shot ' + str(n) for n in stuck)}" if stuck else ""
    go = lambda no, more="": make(
        p,
        worker,
        say,
        fixed,
        no,
        d["version"],
        (note or f"From version {d['version']}: changed {', '.join('shot ' + str(n) for n in sorted(drop)[:8])}{told}") + more,
    )
    try:
        return go(ban)
    except ValueError as e:
        if redo and len(ban) > len(firm):
            return go(firm, ". Some clips came back because few others fit")  # new clips first, the old ones only if there is nothing else
        raise (
            ValueError("No other read clip fits there, so nothing was changed. Read more clips from this place, or allow more places.")
            if "not enough" in str(e)
            else e
        )


def replacements(project, n, version=None, query="", limit=6):
    """Other clips that would fit one shot, without changing anything."""
    d = load(project, version)
    p, m = d["settings"], song(d)
    s = next((x for x in d["shots"] if x["n"] == int(n)), None)
    if not s:
        raise KeyError(f"There is no shot {n}")
    w = [dict(query=query, _where="any")] if query else []
    ids, info, found, asked, _ = pool(dict(p, exclude_ids=[*(p.get("exclude_ids") or []), s["id"]]), w, 110, lambda x: None)
    used = {x["asset"] for x in d["shots"]}
    l = s["end"] - s["start"]
    out = []
    slot = dict(
        start=s["start"],
        end=s["end"],
        first=s["n"] == 1,
        last=s["n"] == len(d["shots"]),
        pos=s["start"] / p["duration"],
        section=section_at(m, p["music_start"] + s["start"] + 0.05),
        energy=energy(m, p["music_start"] + s["start"], p["music_start"] + s["end"]),
        cut_on=s["cut_on"],
        wishes=[0] if w else [],
    )
    for k in ids:
        x = Clip(info[k], found.get(k, 0.3))
        x.wish = {0: asked[0].get(k, 0)} if w else {}
        if x.asset in used:
            continue
        o = fit(k, x, slot, m, STYLES[p["style"]], p["music_start"])
        y = s.get("sync")
        if y and x.anchors:
            for a in x.anchors:
                if (
                    anchors.FITS[a["kind"]].get(y["music"], 0) >= 0.6
                    and a["confidence"] >= anchors.SURE
                    and x.lo <= a["t"] - (y["at"] - s["start"])
                    and a["t"] + s["end"] - y["at"] <= x.hi
                ):
                    o = [(o[0][0] + 0.5 * a["confidence"] if o else 1, a["t"] - (y["at"] - s["start"]), (a,), [])]
        if o:
            out.append(
                (
                    o[0][0],
                    dict(
                        id=k,
                        clip_in=r2(o[0][1]),
                        clip_out=r2(o[0][1] + l),
                        moment=o[0][2][0]["kind"] if o[0][2] else None,
                        description=x.r["description"][:160],
                        place=x.r["place"],
                        cinematic=x.cine,
                        quality=x.q,
                    ),
                )
            )
    out.sort(key=lambda o: -o[0])
    return dict(
        shot=s["n"],
        now=s["description"][:120],
        seconds=r2(l),
        options=[{k: v for k, v in o[1].items() if v is not None} for o in out[: max(1, min(int(limit), 15))]],
    )


def brief(d, detail=False):
    """The list an assistant reads: about 60 words a shot, more only when asked."""
    p = d["settings"]
    rows = []
    for s in d["shots"]:
        y = s.get("sync")
        e = dict(
            n=s["n"],
            at=[r2(s["start"]), r2(s["end"])],
            id=s["id"],
            clip=[r2(s["clip_in"]), r2(s["clip_out"])],
            what=s["description"][: 220 if detail else 110],
            place=s["place"],
            section=s["section"],
            cut_on=s["cut_on"],
            sync=dict(music=y["music"], at=r2(y["at"]), visual=y["visual"], confidence=y["confidence"], plus_minus=y["plus_minus"])
            if y
            else None,
            why=s["why"][: 240 if detail else 130],
            audio=s["audio"]["use"],
            locked=s["locked"] or None,
            speed=s.get("speed"),
            colour=s.get("colour"),
            review=s.get("review"),
            transition=s["transition"] if s["transition"] != "cut" else None,
        )
        if detail:
            e.update(audio=s["audio"], handles=s["handles"], date=s["date"], clip_seconds=s["clip_seconds"])
        rows.append({k: v for k, v in e.items() if v not in (None, "")})
    return dict(
        project=d["project"],
        version=d["version"],
        note=d["note"],
        style=p["style"],
        shape=p["aspect"],
        seconds=d["check"]["seconds"],
        music=dict(file=p["music"].rsplit("/", 1)[-1], start=p["music_start"], end=r3(p["music_start"] + d["check"]["seconds"])),
        shots=rows,
        synchronized=sum(1 for s in d["shots"] if s.get("sync")),
        check=dict(ok=d["check"]["ok"], **{k: d["check"][k] for k in ("problems", "warnings") if d["check"][k]}),
        notes=d["notes"],
        timing=d["timing"] if detail else None,
        tips="sync says which visual moment lands on which musical one. confidence and plus_minus are honest limits, in seconds. Videos only.",
    )
