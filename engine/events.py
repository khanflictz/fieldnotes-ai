"""Groups everything into outings by time and distance. Uses only dates, GPS and words already in the catalog, so it takes about a second."""

import collections
import json
import math

GAP, HOP, KM = 2 * 3600, 20 * 60, 2.0  # a new event after two quiet hours, or after 20 minutes if the next place is over 2 km away
THEMES = dict(
    waterfall="waterfall",
    beach="beach",
    temple="temple",
    boat="boat ride",
    watercraft="boat ride",
    motorcycle="motorcycle",
    rice_field="rice fields",
    cave="cave",
    volcano="volcano",
    aquarium="aquarium",
    zoo="zoo",
    restaurant="restaurant",
    food="food",
    market="market",
    fireworks="fireworks",
    concert="concert",
    airport="airport",
    aircraft="airport or flight",
    train="train",
    snow="snow",
    swimming_pool="pool",
    museum="museum",
    sunset_sunrise="sunrise or sunset",
    mountain="mountains",
    forest="forest",
    skyscraper="city",
    wedding="wedding",
    lantern="lanterns",
    bridge="bridge",
    rice_paddy="rice fields",
)


def km(a, b, c, d):
    p = math.pi / 180
    h = math.sin((c - a) * p / 2) ** 2 + math.cos(a * p) * math.cos(c * p) * math.sin((d - b) * p / 2) ** 2
    return 12742 * math.asin(math.sqrt(min(1, h)))


def part_of_day(hour):
    return "night" if hour < 5 or hour >= 21 else "morning" if hour < 12 else "afternoon" if hour < 17 else "evening"


def rebuild(c):
    rows = c.execute(
        "SELECT id,created,day,lat,lon,place,country,kind,duration FROM assets WHERE missing=0 AND screenshot=0 AND created>0 ORDER BY created,id"
    ).fetchall()
    groups, last, spot = [], None, None
    for r in rows:
        gap = r["created"] - last if last else 1e9
        far = km(*spot, r["lat"], r["lon"]) if spot and r["lat"] is not None else 0
        if gap > GAP or (gap > HOP and far > KM):
            groups.append([])
            spot = None
        groups[-1].append(r)
        last = r["created"]
        if r["lat"] is not None:
            spot = (r["lat"], r["lon"])
    words = {}
    for r in c.execute("SELECT s.asset_id a, s.labels, s.environment FROM segments s"):
        w = {THEMES[k] for k, v in json.loads(r["labels"]).items() if k in THEMES and v >= 0.4}
        if r["environment"] and r["environment"].replace("_", " ") in ("waterfall", "beach", "temple", "market", "rice field"):
            w.add(THEMES.get(r["environment"], r["environment"]))
        if w:
            words.setdefault(r["a"], set()).update(w)
    old = {r[0]: r[1] for r in c.execute("SELECT id,event_id FROM assets")}
    new, evs = {}, []
    for g in groups:
        e = g[0]["id"]
        gps = [r for r in g if r["lat"] is not None]
        places = collections.Counter((r["place"], r["country"]) for r in g if r["country"])
        (place, country), n = places.most_common(1)[0] if places else ((None, None), 0)
        path = sum(km(a["lat"], a["lon"], b["lat"], b["lon"]) for a, b in zip(gps, gps[1:]))
        seen = collections.Counter(w for r in g for w in words.get(r["id"], ()))
        # Named only from facts: where, when, and what at least a fifth of the items show.
        lon = gps[0]["lon"] if gps else None
        hour = int((g[0]["created"] / 3600 + (round(lon / 15) if lon is not None else 0)) % 24)
        themes = [w for w, k in seen.most_common(3) if k >= max(2, len(g) * 0.2)]
        about = " · ".join(
            filter(
                None,
                [
                    place or country or "Place unknown",
                    (part_of_day(hour) if lon is not None else None),
                    ", ".join(themes),
                    f"{path:.0f} km covered" if path > 25 else None,
                ],
            )
        )
        evs.append(
            (
                e,
                g[0]["created"],
                g[-1]["created"],
                g[0]["day"],
                place,
                country,
                sum(r["lat"] for r in gps) / len(gps) if gps else None,
                sum(r["lon"] for r in gps) / len(gps) if gps else None,
                round(path, 1),
                len(g),
                sum(r["kind"] == "video" for r in g),
                round(sum(r["duration"] or 0 for r in g)),
                about,
            )
        )
        for r in g:
            new[r["id"]] = e
    c.execute("DELETE FROM events")
    c.executemany("INSERT INTO events VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)", evs)
    c.executemany("UPDATE assets SET event_id=? WHERE id=?", [(e, i) for i, e in new.items() if old.get(i) != e])
    c.commit()
    return len(evs)
