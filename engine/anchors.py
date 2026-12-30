"""Exact visual moments inside a clip: when something appears, when movement starts, peaks or settles. Only shortlisted clips are read this closely."""

import base64
import json
import time
import zlib
from pathlib import Path
import numpy as np
import core
import moments

VERSION = 1
HZ = 30
LONG = 40  # seconds of one scene that are read at most
T, VX, VY, ZOOM, ACT, LIGHT, SHARP, RAW = range(8)
# What each kind of moment goes well with in the music, 0 to 1.
FITS = dict(
    reveal=dict(climax=1, drop=0.95, section=0.8, accent=0.55),
    obstruction_clear=dict(climax=0.95, drop=0.95, section=0.8, accent=0.6),
    composition_change=dict(climax=0.6, drop=0.6, section=0.6, accent=0.5),
    movement_start=dict(drop=0.85, climax=0.65, section=0.75, accent=0.6),
    movement_peak=dict(climax=0.75, drop=0.8, accent=0.75, section=0.4),
    movement_end=dict(phrase=0.8, section=0.6, ending=0.8, accent=0.35),
    jump=dict(drop=0.95, climax=0.85, accent=0.95, section=0.6),
    impact=dict(accent=0.95, drop=0.9, climax=0.7, section=0.5),
    subject_enter=dict(section=0.7, accent=0.6, drop=0.5, climax=0.45),
    subject_exit=dict(phrase=0.6, section=0.5, ending=0.6),
    direction_change=dict(accent=0.6, section=0.5),
    lighting_change=dict(climax=0.7, drop=0.75, section=0.75, accent=0.5),
    smile=dict(pause=0.7, section=0.6, accent=0.5, phrase=0.5),
    laughter=dict(pause=0.95, section=0.6, phrase=0.6),
)
SURE = 0.5  # below this a moment is never promised as synchronized


def pack(tr):
    return zlib.compress(json.dumps(tr, separators=(",", ":")).encode(), 6)


class Trace:
    """One scene as numbers, 30 times a second."""

    def __init__(self, d):
        self.r = np.array(d["rows"], "f4")
        self.t = np.round(self.r[:, T], 3).astype("f8")
        self.g = np.frombuffer(base64.b64decode(d["grid"]), "u1").reshape(len(self.r), -1).astype("f4") / 255
        self.people = d["people"]
        self.lo, self.hi, self.duration = d["from"], d["to"], d["duration"]
        k = np.hanning(9)[1:-1]
        k /= k.sum()
        sm = lambda v: np.convolve(np.pad(v, 3, mode="edge"), k, "valid")
        self.vx, self.vy, self.zoom, self.act = (sm(self.r[:, i]) for i in (VX, VY, ZOOM, ACT))
        self.speed = np.hypot(self.vx, self.vy) + abs(self.zoom)

    def at(self, t):
        return int(np.clip(np.searchsorted(self.t, t), 0, len(self.t) - 1))

    def span(self, a, b):
        i = self.at(a)
        return slice(i, max(i + 1, self.at(b)))

    def edge(self, t, side):
        """How the picture looks and moves in the third of a second beside a cut."""
        s = self.span(t, t + 0.35) if side > 0 else self.span(max(self.lo, t - 0.35), t)
        g = self.g[s].mean(0).reshape(12, 12, 3)
        return dict(
            vx=float(self.vx[s].mean()),
            vy=float(self.vy[s].mean()),
            zoom=float(self.zoom[s].mean()),
            color=g.mean((0, 1)),
            light=float(g.mean()),
            contrast=float(g.mean(2).std()),
            grid=g,
        )

    def frozen(self, a=None, b=None):
        """Longest time the picture did not change at all. Real video always has some noise, a photo or freeze frame has none."""
        s = self.span(a if a is not None else self.lo, b if b is not None else self.hi)
        best = run = 0
        for v in self.r[s, RAW]:
            run = run + 1 if v <= 0.002 else 0
            best = max(best, run)
        return best / HZ

    def energy(self, a, b):
        s = self.span(a, b)
        return float(np.clip(self.speed[s].mean() * 1.1 + self.act[s].mean() * 7, 0, 1))


def find(tr, sounds=(), known=()):
    """All anchors of one trace. `known` are the rough moments the picture model named, which raise confidence when they agree."""
    out, t, n = [], tr.t, len(tr.t)
    if n < HZ * 0.8:
        return out

    def add(at, kind, conf, margin, why):
        if tr.lo + 0.1 <= at <= tr.hi - 0.1:
            out.append(
                dict(
                    t=round(float(at), 3),
                    kind=kind,
                    confidence=round(float(np.clip(conf, 0.05, 0.95)), 2),
                    plus_minus=round(max(0.04, float(margin)), 2),
                    before=round(float(at - tr.lo), 2),
                    after=round(float(tr.hi - at), 2),
                    why=why,
                )
            )

    says = lambda at, *kinds: any(k["kind"] in kinds and k["start"] - 0.6 <= at <= k["end"] + 0.6 for k in known)
    # ---- the picture becomes a different picture ----
    G = tr.g
    c = np.concatenate([np.zeros((1, G.shape[1])), np.cumsum(G, 0)])
    mean = lambda a, b: (c[np.clip(b, 0, n)] - c[np.clip(a, 0, n)]) / np.maximum(1, np.clip(b, 0, n) - np.clip(a, 0, n))[:, None]
    I = np.arange(n)
    turns = []
    for w in (12, 36):
        d = np.sqrt(((mean(I, I + w) - mean(I - w, I)) ** 2).mean(1))
        d[:6] = d[-6:] = 0
        for i in np.argsort(-d):
            if d[i] < 0.1 or len(turns) > 8:
                break
            if d[i] >= d[max(0, i - 15) : i + 16].max() - 1e-9 and all(abs(i - j) > 24 for j, *_ in turns):
                turns.append((int(i), w, float(d[i])))
    for i, w, d in turns:
        a, b = max(0, i - 2 * w - 9), min(n, i + 2 * w + 9)
        pre, post = G[a : max(a + 3, i - w)].mean(0), G[min(b - 3, i + w) : b].mean(0)
        ax = post - pre
        size = float(np.sqrt((ax**2).mean()))
        if size < 0.08:
            continue
        p = (G[a:b] - pre) @ ax / float(ax @ ax)
        up = lambda q: a + int(np.argmax(np.convolve(p, np.ones(3) / 3, "same") >= q))
        i25, i50, i75 = up(0.25), up(0.5), up(0.75)
        wide = (t[i75] - t[i25]) / 2 if i75 > i25 else 0
        at = t[i50]
        s = slice(max(0, i25 - 3), min(n, i75 + 4))
        move, own = float(tr.speed[s].mean()), float(tr.act[s].mean())
        D0, D1 = pre.reshape(-1, 3).mean(1).std(), post.reshape(-1, 3).mean(1).std()
        L0, L1 = float(pre.mean()), float(post.mean())
        flat = (
            float(np.corrcoef(pre.reshape(-1, 3).mean(1), post.reshape(-1, 3).mean(1))[0, 1]) > 0.8
        )  # the same picture, only lighter or darker
        stay = float(np.sqrt(((G[min(n - 1, i75 + 3) : min(n, i75 + 24)] - post) ** 2).mean())) if i75 + 4 < n else 1
        conf = 0.3 + min(0.3, size * 1.3) + 0.2 * (1 - min(1, wide / 0.9)) + (0.1 if stay < size * 0.6 else -0.1)
        if flat and abs(L1 - L0) > 0.1:
            add(at, "lighting_change", conf, wide, f"The light goes {'up' if L1 > L0 else 'down'}")
        elif (D1 > D0 * 1.25 or L1 > L0 + 0.08) and own > 0.03 and wide < 0.7 and D0 < 0.2:
            add(
                at,
                "obstruction_clear",
                conf + (0.12 if says(at, "reveal") else 0),
                wide,
                "Something in front moves away and the view opens",
            )
        elif says(at, "reveal", "arrival", "scenery_change") or (D1 > D0 * 1.12 and L1 > L0 - 0.03):
            add(
                at,
                "reveal",
                conf + (0.12 if says(at, "reveal", "arrival") else 0.05 if says(at, "scenery_change") else -0.05),
                wide,
                "A new view takes over the picture" + (" as the camera moves" if move > 0.12 else ""),
            )
        else:
            add(at, "composition_change", conf - 0.05, wide, "The picture changes to another view")

    # ---- movement ----
    def ends(v, lo, hi, a_kind, b_kind, what):
        on = v > hi
        i = 0
        while i < n:
            if on[i]:
                j = i
                while j < n and v[j] > lo:
                    j += 1
                base = float(v[max(0, i - 20) : max(1, i - 4)].mean()) if i > 8 else 1
                rest = float(v[j + 4 : j + 24].mean()) if j < n - 12 else 1
                top = float(v[i:j].max())
                if j - i > 12 and base < lo and i > 8:
                    k = i
                    while k > 0 and v[k] > (base + top) / 4 + base / 2:
                        k -= 1
                    add(t[k], a_kind, 0.4 + min(0.35, (top - base) * 0.8), 0.1, f"{what} starts")
                if j - i > 12 and rest < lo and j < n - 12:
                    add(t[min(n - 1, j)], b_kind, 0.4 + min(0.35, (top - rest) * 0.8), 0.12, f"{what} comes to rest")
                i = j
            i += 1

    ends(tr.speed, 0.07, 0.18, "movement_start", "movement_end", "Camera movement")
    ends(tr.act, 0.02, 0.05, "movement_start", "movement_end", "Movement in the picture")
    for v, name, floor in ((tr.speed, "Camera movement", 0.35), (tr.act, "Movement in the picture", 0.07)):
        i = int(v[6:-6].argmax()) + 6 if n > 20 else 0
        if v[i] > floor and v[i] > 1.8 * np.median(v):
            add(t[i], "movement_peak", 0.35 + min(0.3, (v[i] / (np.median(v) + 1e-6) - 1.8) * 0.12), 0.15, f"{name} is fastest")
    for v, name in ((tr.vx, "sideways"), (tr.vy, "up and down")):
        for i in range(12, n - 12):
            a, b = v[i - 12 : i].mean(), v[i : i + 12].mean()
            if v[i - 1] * v[i] <= 0 and a * b < 0 and min(abs(a), abs(b)) > 0.12:
                add(t[i], "direction_change", 0.5, 0.15, f"The camera turns back, {name}")
                break
    # ---- people ----
    P = tr.people
    pt = [p["t"] for p in P]
    has = [p["n"] > 0 for p in P]
    for i in range(3, len(P) - 2):
        if not any(has[i - 3 : i]) and all(has[i : i + 3]):
            add(
                pt[i] - 0.1,
                "subject_enter",
                0.5 + 0.1 * (max(p.get("box", [0] * 4)[3] for p in P[i : i + 3]) > 0.3),
                0.2,
                "A person comes into view",
            )
        if i > 3 and all(has[i - 3 : i]) and not any(has[i : i + 3]):
            add(pt[i] - 0.1, "subject_exit", 0.5, 0.2, "The person leaves the picture")
        sm = [p.get("smile") for p in P]
        if sm[i] and sm[i + 1] and sm[i + 2] and not any(sm[i - 3 : i]) and any(x is False for x in sm[i - 3 : i]):
            add(pt[i] - 0.1, "smile", 0.45, 0.25, "A smile starts (a guess)")
    for i in range(2, len(P) - 2):  # feet of the biggest person go up and come back
        b = [P[j].get("box") for j in range(i - 2, i + 3)]
        if all(b):
            feet = [x[1] + x[3] for x in b]
            h = np.median([x[3] for x in b])
            shape = max(x[3] for x in b) / (min(x[3] for x in b) + 1e-6)
            if (
                h > 0.15
                and feet[2] < min(feet[0], feet[4]) - 0.12 * h
                and feet[4] < 0.97
                and shape < 1.25
                and tr.speed[tr.at(pt[i])] < 0.25
            ):
                add(pt[i], "jump", 0.45, 0.2, "Somebody may jump here (a guess)")
    for s in sounds:
        if s["name"] in moments.LAUGH and s["conf"] >= 0.5:
            add(s["start"] + 0.2, "laughter", 0.3 + 0.5 * s["conf"], 0.8, "Laughter can be heard")
    raw = tr.r[:, ACT]
    med = float(np.median(raw)) + 0.004
    for i in range(6, n - 9):
        if (
            raw[i] > 7 * med
            and raw[i] > 0.09
            and raw[i] == raw[max(0, i - 9) : i + 10].max()
            and raw[min(n - 1, i + 7)] < raw[i] * 0.4
            and not any(abs(o["t"] - t[i]) < 0.4 for o in out)
        ):
            add(t[i] - 0.05, "impact", 0.45, 0.1, "A sudden, short burst of movement")
    out.sort(key=lambda o: -o["confidence"])
    keep = []
    for o in out:
        if sum(k["kind"] == o["kind"] for k in keep) < 3 and not any(
            abs(k["t"] - o["t"]) < 0.5
            and (
                k["kind"] == o["kind"] or {k["kind"], o["kind"]} <= {"reveal", "composition_change", "obstruction_clear", "lighting_change"}
            )
            for k in keep
        ):
            keep.append(o)
    return sorted(keep[:12], key=lambda o: o["t"])


def window(s, duration):
    """The part of a scene that is read. Long scenes: around their best moment."""
    a, b = s["start"], s["end"]
    if b - a > LONG:
        m = (
            core.db()
            .execute("SELECT start,end FROM moments WHERE segment_id=? ORDER BY kind='steady_shot',confidence DESC LIMIT 1", (s["id"],))
            .fetchone()
        )
        mid = (m["start"] + m["end"]) / 2 if m else (a + b) / 2
        a = min(max(a, mid - LONG / 2), b - LONG)
        b = a + LONG
    return round(max(0, a), 2), round(min(duration or b, b), 2)


def trace(sid):
    r = core.db().execute("SELECT data FROM traces WHERE segment_id=? AND version=?", (sid, VERSION)).fetchone()
    return Trace(json.loads(zlib.decompress(r["data"]))) if r else None


def of(sid):
    return [
        dict(r)
        for r in core.db().execute(
            "SELECT t,kind,confidence,plus_minus,before,after,why FROM anchors WHERE segment_id=? ORDER BY t", (sid,)
        )
    ]


def refine(ids, worker, say=lambda m: None, stop=lambda: False):
    """Reads the scenes that were not read closely before. About a second each; saved, so it happens once."""
    from concurrent.futures import ThreadPoolExecutor

    c = core.db()
    s = core.settings()
    have = {r[0] for r in c.execute("SELECT segment_id FROM traces WHERE version=?", (VERSION,))}
    todo = [i for i in dict.fromkeys(ids) if i not in have]
    bad = {}
    t0 = time.time()
    rows = {
        r["id"]: r
        for r in c.execute(
            f"SELECT s.id,s.start,s.end,s.asset_id,a.duration,a.ref,a.kind,src.kind sk,src.path sp FROM segments s JOIN assets a ON a.id=s.asset_id JOIN sources src ON src.id=a.source_id WHERE s.id IN ({','.join(map(str, todo)) or 0})"
        )
    }

    def one(i):
        r = rows.get(i)
        if stop() or r is None:
            return i, None
        if r["kind"] != "video":
            return i, ValueError("This is a photo. Only videos are used.")
        a, b = window(r, r["duration"])
        try:
            return i, worker.ask(
                cmd="trace",
                network=s["use_icloud"],
                timeout=240,
                **{"from": a, "to": b},
                **(dict(id=r["ref"]) if r["sk"] == "photos" else dict(path=str(Path(r["sp"]) / r["ref"]))),
            )
        except Exception as e:
            return i, e

    with ThreadPoolExecutor(3) as ex:
        for n, (i, d) in enumerate(ex.map(one, todo)):
            say(f"Finding exact moments, {n + 1} of {len(todo)}")
            if d is None:
                continue
            if isinstance(d, Exception):
                bad[i] = str(d)[:200]
                continue
            save(c, i, rows[i]["asset_id"], d)
    return dict(read=len(todo) - len(bad), failed=bad, seconds=round(time.time() - t0, 1))


def save(c, sid, asset, d):
    d = {k: d[k] for k in ("rows", "grid", "people", "from", "to", "duration")}
    tr = Trace(d)
    c.execute("DELETE FROM anchors WHERE segment_id=?", (sid,))
    known = c.execute("SELECT kind,start,end FROM moments WHERE segment_id=?", (sid,)).fetchall()
    noise = c.execute("SELECT name,start,conf FROM sounds WHERE asset_id=? AND start>=? AND start<?", (asset, tr.lo, tr.hi)).fetchall()
    c.execute("INSERT OR REPLACE INTO traces VALUES(?,?,?)", (sid, VERSION, pack(d)))
    c.executemany(
        "INSERT INTO anchors(segment_id,t,kind,confidence,plus_minus,before,after,why) VALUES(?,?,?,?,?,?,?,?)",
        [(sid, *(o[k] for k in ("t", "kind", "confidence", "plus_minus", "before", "after", "why"))) for o in find(tr, noise, known)],
    )
    c.commit()


def search(ids=None, kind=None, place=None, min_confidence=0, limit=15):
    """Anchors already found, best first."""
    w, a = ["n.confidence>=?", "a.missing=0", "a.kind='video'"], [float(min_confidence)]
    if ids:
        w.append(f"n.segment_id IN ({','.join(str(int(i)) for i in ids)})")
    if kind:
        k = [kind] if isinstance(kind, str) else list(kind)
        w.append(f"n.kind IN ({','.join('?' * len(k))})")
        a += k
    if place:
        w.append("(a.place LIKE ? OR a.country LIKE ?)")
        a += [f"%{place}%"] * 2
    q = (
        core.db()
        .execute(
            f"SELECT n.*,s.description,a.place,a.country FROM anchors n JOIN segments s ON s.id=n.segment_id JOIN assets a ON a.id=s.asset_id WHERE {' AND '.join(w)} ORDER BY n.confidence DESC",
            a,
        )
        .fetchall()
    )
    n = max(1, min(int(limit), 60))
    return dict(
        matches=len(q),
        read_closely=core.db().execute("SELECT count(*) FROM traces").fetchone()[0],
        results=[
            dict(
                id=r["segment_id"],
                time=r["t"],
                kind=r["kind"],
                confidence=r["confidence"],
                plus_minus=r["plus_minus"],
                before=r["before"],
                after=r["after"],
                goes_with=[k for k, v in sorted(FITS[r["kind"]].items(), key=lambda x: -x[1]) if v >= 0.7],
                why=r["why"],
                description=r["description"][:110],
                place=r["place"] or r["country"],
            )
            for r in q[:n]
        ],
        note="Only clips that were read closely have these. Give up to 12 ids with find_new to read more.",
    )
