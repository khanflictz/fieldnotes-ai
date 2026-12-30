"""Makes a practice catalog from computer-drawn footage. No real photo, person, place or recording is used.

    python3.12 scripts/demo_catalog.py /tmp/fieldnotes-demo
    "build/Fieldnotes AI.app/Contents/MacOS/Fieldnotes" --test-data /tmp/fieldnotes-demo

The descriptions are written here by hand, not by a model: this shows the interface and feeds the tests, it does not measure the AI.
"""

import datetime
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

W, H, SECONDS = 640, 360, 8
DAY = datetime.datetime(2025, 6, 2, tzinfo=datetime.UTC)
ELLERY, PASS, MINNA = ("Port Ellery", 44.10, -3.20), ("Harrow Pass", 44.62, -2.71), ("Lake Minna", 44.85, -2.30)
# scene, day, hour, town, daytime, environment, shot, movement, words, moods, roles, sound, spoken line
SCENES = [
    ("sea", 0, 6.2, ELLERY, "sunrise_or_sunset", "beach", "wide", "pan right", "Calm sea at sunrise with low orange light over the water", ["peaceful", "nostalgic"], ["opening_hook", "establishing"], "sea_waves", None),
    ("sea", 0, 10, ELLERY, "day", "sea", "wide", "pan left", "Blue water and a clear sky seen from the harbour wall", ["peaceful"], ["establishing"], "sea_waves", "The harbour opens at ten"),
    ("town", 0, 13, ELLERY, "day", "city", "medium", "pan right", "Row of coloured houses along the harbour street", ["happy"], ["b_roll"], "chatter", None),
    ("town", 0, 21.5, ELLERY, "night", "city", "wide", "pan right", "Harbour town at night with lit windows and dark hills", ["nightlife", "atmospheric"], ["closing"], None, None),
    ("hills", 1, 8, PASS, "day", "mountain", "wide", "pan left", "Green mountains under a pale morning sky", ["adventurous", "cinematic"], ["reveal", "climax"], "wind", None),
    ("hills", 1, 9, PASS, "day", "mountain", "wide", "pan right", "Mountain ridges one behind another in thin haze", ["dramatic"], ["establishing"], "wind", "We are almost at the top"),
    ("hills", 1, 12, PASS, "day", "countryside", "wide", "static", "Rolling green hills with a bright midday sky", ["freedom"], ["b_roll"], "bird_chirp_tweet", None),
    ("hills", 1, 20.4, PASS, "sunrise_or_sunset", "mountain", "wide", "pan right", "Mountain silhouettes at sunset, orange fading to violet", ["reflective", "cinematic"], ["closing", "climax"], None, None),
    ("rain", 2, 9, MINNA, "day", "forest", "medium", "static", "Rain falling in front of a dark forest edge", ["atmospheric"], ["detail"], "rain", None),
    ("rain", 2, 10, MINNA, "day", "river_or_lake", "wide", "pan right", "Rain on a grey lake with hills behind it", ["reflective"], ["b_roll"], "rain", "Let us wait until the rain stops"),
    ("sea", 2, 15, MINNA, "day", "river_or_lake", "wide", "pan left", "Still lake with soft reflections in the afternoon", ["peaceful"], ["reveal"], "stream_burbling", None),
    ("hills", 2, 19.9, MINNA, "sunrise_or_sunset", "river_or_lake", "wide", "pan left", "Last light on the hills above the lake", ["nostalgic", "peaceful"], ["reflection", "closing"], None, None),
]  # fmt: skip
SKY = dict(day=((92, 150, 214), (205, 226, 240)), sunrise_or_sunset=((74, 62, 118), (250, 160, 92)), night=((8, 12, 30), (28, 36, 66)))


def draw(kind, daytime, seed, w=W * 2, h=H):
    """One wide still. The clip is a window that moves over it."""
    r = np.random.default_rng(seed)
    top, low = (np.array(c, "f4") for c in SKY[daytime])
    y, x = np.mgrid[0:h, 0:w].astype("f4")
    k = np.clip(y / (h * 0.62), 0, 1)[..., None]
    img = top * (1 - k) + low * k
    if daytime != "day":
        d = np.hypot(x - w * 0.36, y - h * 0.5)
        img += np.exp(-((d / 46) ** 2))[..., None] * np.array([90, 74, 40] if daytime != "night" else [30, 34, 46], "f4")
    if kind == "rain":
        img = img * 0.35 + np.array([92, 102, 112], "f4") * 0.65
    dim = dict(day=1.0, sunrise_or_sunset=0.42, night=0.22)[daytime] * (0.6 if kind == "rain" else 1)
    layers = 4 if kind == "hills" else 2
    for n in range(layers):
        line = h * (0.40 + 0.13 * n) + sum(
            np.sin(x[0] / w * np.pi * f * 2 + r.uniform(0, 6.3)) * h * 0.075 / (f**0.75) for f in (1.5, 3.1, 6.7, 13.3)
        )
        near = (n + 1) / layers
        color = (np.array([118, 146, 158], "f4") * (1 - near) + np.array([52, 96, 58], "f4") * near) * dim
        img = np.where((y > line)[..., None], color * (1 - 0.18 * (y / h))[..., None], img)
    if kind in ("sea", "rain"):
        ripple = np.sin(y * 0.9 + np.sin(x * 0.035 + y * 0.2) * 2.2) * 7 * np.clip((y - h * 0.6) / (h * 0.2), 0, 1)
        img = np.where((y > h * 0.62)[..., None], (low * 0.62 + np.array([20, 62, 92], "f4") * 0.38) * (dim**0.4) + ripple[..., None], img)
    if kind == "town":
        at = 0
        while at < w:
            bw, bh = int(r.integers(44, 84)), int(r.integers(70, 150))
            paint = np.array(r.choice([[206, 120, 92], [224, 188, 112], [118, 160, 172], [214, 206, 190], [170, 96, 104]]), "f4") * dim
            img[h * 5 // 6 - bh : h * 5 // 6, at : at + bw] = paint
            for wy in range(h * 5 // 6 - bh + 14, h * 5 // 6 - 20, 26):
                for wx in range(at + 9, min(at + bw - 12, w - 12), 20):
                    lit = daytime == "night" and r.random() < 0.6
                    img[wy : wy + 13, wx : wx + 9] = (250, 208, 122) if lit else paint * 0.55
            at += bw + 3
        img[h * 5 // 6 :] = np.array([96, 98, 104], "f4") * dim
    if kind == "rain":
        for _ in range(900):
            px, py, n = int(r.integers(0, w - 8)), int(r.integers(0, h - 22)), int(r.integers(8, 20))
            img[np.arange(py, py + n), px + np.arange(n) // 5] += 42
    return np.clip(img + r.normal(0, 1.6, (h, w, 1)), 0, 255).astype("u1")


def ffmpeg(*args, data=None):
    exe = next((p for p in ("/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg") if Path(p).exists()), "ffmpeg")
    return subprocess.run([exe, "-v", "error", "-y", *args], input=data, capture_output=True, check=True).stdout


def film(job):
    i, scene, media = job
    still = draw(scene[0], scene[4], i)
    ppm = f"P6 {W * 2} {H} 255\n".encode() + still.tobytes()
    picture = ["-f", "image2pipe", "-c:v", "ppm", "-i", "-"]
    x = {"pan right": f"(iw-ow)*t/{SECONDS}", "pan left": f"(iw-ow)*(1-t/{SECONDS})"}.get(scene[7], "0")
    slide = f"crop={W}:{H}:x='{x}'"
    path = media / f"scene_{i + 1:02}.mov"
    tone = ["-f", "lavfi", "-i", f"anoisesrc=a=0.02:c=pink:d={SECONDS}:r=48000:s={i}"]
    ffmpeg(*picture, *tone, "-t", str(SECONDS), "-vf", "loop=loop=-1:size=1,setpts=N/30/TB," + slide, "-r", "30", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac", str(path), data=ppm)  # fmt: skip
    return path, ffmpeg(*picture, "-frames:v", "1", "-vf", f"crop={W}:{H}:x=0,scale=480:-1", "-q:v", "4", "-f", "mjpeg", "-", data=ppm)


def build(folder):
    """Fills a new catalog and returns its database connection."""
    folder = Path(folder).resolve()
    if folder.exists() and any(folder.iterdir()):
        raise SystemExit(f"{folder} is not empty. Choose a new folder.")
    media = folder / "media"
    media.mkdir(parents=True)
    os.environ["FIELDNOTES_DATA"] = str(folder)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))
    import core
    import events

    core.setup()
    core.set_setting("projects_dir", str(folder / "projects"))
    c = core.db()
    src = c.execute("INSERT INTO sources(kind,name,path) VALUES('folder','Demo footage',?)", (str(media),)).lastrowid
    with ThreadPoolExecutor(4) as ex:
        films = list(ex.map(film, [(i, s, media) for i, s in enumerate(SCENES)]))
    versions = {k + "_v": v for k, v in core.VERSIONS.items()}
    for i, (s, (path, thumb)) in enumerate(zip(SCENES, films, strict=True)):
        kind, day, hour, (town, lat, lon), daytime, env, shot, motion, words, moods, roles, sound, spoken = s
        when = DAY + datetime.timedelta(days=day, hours=hour)
        asset = dict(uid=f"demo:{i}", source_id=src, ref=path.name, filename=path.name, kind="video", created=when.timestamp(), day=when.strftime("%Y-%m-%d"), country="Demoland", place=town, lat=lat + i * 0.001, lon=lon, duration=SECONDS, width=W, height=H, fps=30, camera="Demo camera", **versions)  # fmt: skip
        a = c.execute(f"INSERT INTO assets({','.join(asset)}) VALUES({','.join('?' * len(asset))})", tuple(asset.values())).lastrowid
        cine = 0.55 + 0.4 * (daytime != "day") * (i % 3 != 2) + 0.02 * (i % 5)
        seg = dict(asset_id=a, idx=0, start=0, end=SECONDS, description=words + ".", setting="outdoor", environment=env, daytime=daytime, weather="rain" if kind == "rain" else "clear", light="dim" if daytime == "night" else "soft", shot=shot, tags=json.dumps(words.lower().split()[:4]), moods=json.dumps(moods), roles=json.dumps(roles), motion=motion, speed=0.0 if motion == "static" else 0.3, shake=0.03, sharp=14, brightness=0.5, quality=round(0.7 + 0.02 * (i % 9), 2), cinematic=round(min(cine, 0.95), 2), emotion=0.3, confidence=0.9, cap_v=core.VERSIONS["caption"], thumb=thumb)  # fmt: skip
        g = c.execute(f"INSERT INTO segments({','.join(seg)}) VALUES({','.join('?' * len(seg))})", tuple(seg.values())).lastrowid
        what = "reveal" if "reveal" in roles else "steady_shot"
        c.execute("INSERT INTO moments(asset_id,segment_id,start,end,kind,what,why,quality,cinematic,confidence,margin) VALUES(?,?,?,?,?,?,?,?,?,?,?)", (a, g, 0.5, 7.5, what, words, "drawn that way", 0.8, 0.8, 0.8, 0.1))  # fmt: skip
        if sound:
            c.execute("INSERT INTO sounds VALUES(?,?,?,?,?,?,?)", (a, sound, 0, SECONDS, 0.9, 0.0, 0.9))
        if spoken:
            c.execute("INSERT INTO transcripts(asset_id,start,end,text,lang,english,conf,vad,status) VALUES(?,?,?,?,?,?,?,?,?)", (a, 0.6, 2.8, spoken, "en", None, 0.93, 0.95, "ok"))  # fmt: skip
        core.index_words(c, a)
    events.rebuild(c)
    c.commit()
    return c


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    c = build(sys.argv[1])
    print(f"{c.execute('SELECT count(*) FROM assets').fetchone()[0]} made-up clips in {sys.argv[1]}")
