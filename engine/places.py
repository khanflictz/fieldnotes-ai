"""Offline place names and sun position. No online lookups."""

import collections
import csv
import datetime
import json
import math
import sqlite3
from functools import lru_cache
import core

CITY_DB = "/System/Library/PrivateFrameworks/AppSupport.framework/Versions/A/Resources/CityInfo.db"
_cells = None


def _load():
    global _cells
    _cells = collections.defaultdict(list)
    f = core.RES / "countries.geojson"
    if not f.exists():
        return
    for o in json.loads(f.read_text())["features"]:
        g = o["geometry"]
        for poly in [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]:
            xs, ys = [p[0] for p in poly[0]], [p[1] for p in poly[0]]
            box = (min(xs), max(xs), min(ys), max(ys))
            for i in range(int(box[0] // 3), int(box[1] // 3) + 1):
                for j in range(int(box[2] // 3), int(box[3] // 3) + 1):
                    _cells[i, j].append((box, o["properties"].get("name") or o["properties"].get("ADMIN"), poly))


def _inside(x, y, ring):
    s = False
    for a, b in zip(ring, ring[1:]):
        if (a[1] > y) != (b[1] > y) and x < (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]) + a[0]:
            s = not s
    return s


@lru_cache(maxsize=100000)
def _country(x, y):
    if _cells is None:
        _load()
    near = None
    for dx, dy in (
        (0, 0),
        (0.08, 0),
        (-0.08, 0),
        (0, 0.08),
        (0, -0.08),
        (0.2, 0),
        (-0.2, 0),
        (0, 0.2),
        (0, -0.2),
    ):  # small nudges catch beaches and boats
        for b, name, poly in _cells[(x + dx) // 3, (y + dy) // 3]:
            if (
                b[0] <= x + dx <= b[1]
                and b[2] <= y + dy <= b[3]
                and _inside(x + dx, y + dy, poly[0])
                and not any(_inside(x + dx, y + dy, r) for r in poly[1:])
            ):
                near = near or name
        if near:
            break
    return near


def country(lat, lon):
    return None if lat is None else _country(round(lon, 2), round(lat, 2))


def city(lat, lon, cities):
    """Nearest known city, with 'near' beyond the city's own area."""
    best = None
    for name, a, b, reach in cities:
        d = math.hypot((lat - a) * 111, (lon - b) * 111 * math.cos(math.radians(lat)))
        if d < reach * 3 and (best is None or d / reach < best[0]):
            best = (d / reach, name)
    return None if best is None else best[1] if best[0] <= 1 else "near " + best[1]


def sun(ts, lat, lon):
    """Sun height in degrees, good to about half a degree."""
    n = ts / 86400 + 2440587.5 - 2451545.0
    L, g = math.radians((280.46 + 0.9856474 * n) % 360), math.radians((357.528 + 0.9856003 * n) % 360)
    lam = L + math.radians(1.915 * math.sin(g) + 0.02 * math.sin(2 * g))
    eps = math.radians(23.439)
    ra, dec = math.atan2(math.cos(eps) * math.sin(lam), math.cos(lam)), math.asin(math.sin(eps) * math.sin(lam))
    h = math.radians((280.46061837 + 360.98564736629 * n + lon) % 360) - ra
    la = math.radians(lat)
    return math.degrees(math.asin(math.sin(la) * math.sin(dec) + math.cos(la) * math.cos(dec) * math.cos(h)))


def local_day(ts, lon):
    """Calendar day and hour where it was filmed. Longitude is a good enough clock without a time-zone database."""
    off = round(lon / 15) * 3600 if lon is not None else datetime.datetime.fromtimestamp(ts).astimezone().utcoffset().total_seconds()
    return datetime.datetime.fromtimestamp(ts + off, datetime.UTC).strftime("%Y-%m-%d")


def load_cities():
    """City centres as (name, lat, lon, reach in km). An optional places.csv adds or overrides towns that macOS leaves out."""
    out = []
    f = core.DATA / "places.csv"
    if f.exists():
        with open(f, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                out.append((r["name"], float(r["lat"]), float(r["lon"]), float(r["reach_km"])))
    try:
        c = sqlite3.connect(f"file:{CITY_DB}?mode=ro&immutable=1", uri=True)
        have = {x[0] for x in out}
        out += [(n, a, b, 25) for n, a, b in c.execute("SELECT name,latitude,longitude FROM cities") if n not in have]
        c.close()
    except sqlite3.Error:  # not a public interface: without it only places.csv is used
        pass
    return out
