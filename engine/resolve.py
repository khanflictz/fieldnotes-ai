"""Project folders for DaVinci Resolve: chosen originals, a timeline file, and safe cleanup."""

import json
import os
import re
import shutil
import subprocess
import time
import math
from pathlib import Path

# Only ever reads timelines that Fieldnotes itself wrote.
from xml.etree import ElementTree as E  # nosec B405
import core

MANIFEST = "fieldnotes-project.json"


def folder(name):
    clean = re.sub(r"[^\w .-]", "", name).strip(" .")[:80]
    if not clean:
        raise ValueError("Give the project a name")
    return Path(core.settings()["projects_dir"]).expanduser() / clean


def load(name):
    f = folder(name) / MANIFEST
    if not f.exists():
        raise KeyError("No such project")
    return json.loads(f.read_text())


def save(name, m):
    f = folder(name) / MANIFEST
    t = f.with_suffix(".new")
    t.write_text(json.dumps(m, indent=1, ensure_ascii=False))
    t.replace(f)


ROW = "SELECT s.start s0,s.end s1,s.description,a.*,src.kind sk,src.path sp FROM segments s JOIN assets a ON a.id=s.asset_id JOIN sources src ON src.id=a.source_id WHERE s.id=?"


def fetch(name, m, r, worker):
    """The full-quality copy of one recording. Kept and reused, so several versions of a video share one file."""
    import pipeline

    d = folder(name)
    media = d / "Media"
    c = core.db()
    s = core.settings()
    key = str(r["id"])
    if key not in m["files"] or not Path(m["files"][key]["path"]).exists():
        if core.free_gb() < s["min_free_gb"]:
            raise RuntimeError(f"Less than {s['min_free_gb']} GB free")
        media.mkdir(parents=True, exist_ok=True)
        if r["sk"] == "photos":
            p = worker.ask(cmd="original", id=r["ref"], dir=str(media), timeout=1800)["path"]
        else:
            p = clone(Path(r["sp"]) / r["ref"], media)
        st = os.stat(p)
        m["files"][key] = dict(path=p, size=st.st_size, mtime=st.st_mtime, uid=r["uid"])
        t = pipeline.technical(pipeline.exif([p]).get(p, {}))  # the original finally reveals camera, lens and exposure
        extra = json.loads(t.pop("meta", "{}"))
        keep = {k: t[k] for k in ("camera", "lens", "codec", "bitrate", "color", "fps") if k in t}
        keep["filename"] = Path(p).name
        keep["meta"] = json.dumps({**json.loads(r["meta"] or "{}"), **extra})
        pipeline.Pipeline.upsert(c, r["id"], keep)
        c.commit()
        save(name, m)
    return m["files"][key]["path"]


def manifest(name, **new):
    d = folder(name)
    d.mkdir(parents=True, exist_ok=True)
    return (
        json.loads((d / MANIFEST).read_text())
        if (d / MANIFEST).exists()
        else dict(name=name, created=time.time(), files={}, clips=[], **new)
    )


def gather(name, clips, worker, say=lambda m: None, photos=False):
    """clips: [{id, start?, end?}] in edit order. Copies only what is missing. Videos only, unless photos are asked for by name."""
    d = folder(name)
    c = core.db()
    m = manifest(name)
    problems = []
    new = 0
    if m.get("sequence"):
        raise ValueError("That name belongs to a music sequence. Pick another name.")
    for i, q in enumerate(clips):
        r = c.execute(ROW, (int(q["id"]),)).fetchone()
        if not r:
            problems.append(dict(id=q["id"], error="No such clip"))
            continue
        if r["kind"] != "video" and not photos:
            problems.append(dict(id=q["id"], error="This is a photo. Video projects use videos only."))
            continue
        say(f"Getting original {i + 1} of {len(clips)}")
        try:
            path = fetch(name, m, r, worker)
        except Exception as e:
            problems.append(dict(id=q["id"], error=str(e)[:200]))
            continue
        if r["kind"] == "video" and (bad := still(probe(path))):
            problems.append(dict(id=q["id"], error=bad))
            continue
        a, b = float(q.get("start", r["s0"])), float(q.get("end", r["s1"]))
        if r["kind"] == "video":
            a = max(0, min(a, r["duration"]))
            b = min(b, r["duration"])
            if b - a < 0.05:
                problems.append(dict(id=q["id"], error="The chosen times are empty"))
                continue
        m["clips"].append(
            dict(id=q["id"], asset=r["id"], file=path, kind=r["kind"], start=round(a, 3), end=round(b, 3), description=r["description"])
        )
        new += 1
    if new:
        save(name, m)
    if m["clips"] and new:
        timeline(name, m)
    return dict(folder=str(d), timeline=str(d / "Timeline.xml") if m["clips"] else None, clips=m["clips"], problems=problems)


def still(f):
    """Why this file is not a real video, if it is not."""
    if not f["video"]:
        return "There is no picture in this file"
    if (
        f["codec"] in ("mjpeg", "png", "gif", "bmp", "tiff", "webp")
        and f["frames"] <= 2
        or f["duration"] < 0.2
        or f["frames"]
        and f["frames"] <= 2
    ):
        return "This is a still picture, not a video"


def clone(src, media):
    if not src.exists():
        raise FileNotFoundError("The drive with this file is not connected")
    dest, k = media / src.name, 2
    while dest.exists():
        dest = media / f"{src.stem}-{k}{src.suffix}"
        k += 1
    # On the same disk a clone takes no extra space. Otherwise this is a normal full-quality copy.
    if subprocess.run(["/bin/cp", "-cp", str(src), str(dest)], capture_output=True).returncode:
        shutil.copy2(src, dest)
    return str(dest)


def probe(p):
    r = subprocess.run(
        [
            next((x for x in ("/opt/homebrew/bin/ffprobe", "/usr/local/bin/ffprobe") if Path(x).exists()), "ffprobe"),
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,codec_name,nb_frames,duration,width,height,avg_frame_rate,r_frame_rate,channels,sample_rate:stream_tags=timecode:format_tags=timecode:stream_side_data=rotation:format=duration",
            "-of",
            "json",
            p,
        ],
        capture_output=True,
        text=True,
    )
    d = json.loads(r.stdout or "{}")
    v = next((x for x in d.get("streams", []) if x["codec_type"] == "video"), {})
    a = next((x for x in d.get("streams", []) if x["codec_type"] == "audio"), None)
    n, k = map(int, (v.get("r_frame_rate") or "30/1").split("/"))
    fps = n / k if k else 30
    if not 5 <= fps <= 250:
        n, k = map(int, v["avg_frame_rate"].split("/"))
        fps = n / k
    w, h = v.get("width", 1920), v.get("height", 1080)
    if abs(int(next((x["rotation"] for x in v.get("side_data_list", []) if "rotation" in x), 0))) in (90, 270):
        w, h = h, w
    tc = next(
        (
            t
            for t in [x.get("tags", {}).get("timecode") for x in d.get("streams", []) + [d.get("format", {})]]
            if t and re.fullmatch(r"\d\d:\d\d:\d\d[:;.]\d\d+", t)
        ),
        "00:00:00:00",
    )
    return dict(
        fps=fps,
        w=w,
        h=h,
        duration=float(v.get("duration") or d.get("format", {}).get("duration") or 0),
        video=bool(v),
        codec=v.get("codec_name"),
        frames=int(v.get("nb_frames") or 0),
        average=(lambda q: int(q[0]) / int(q[1]) if int(q[1]) else fps)((v.get("avg_frame_rate") or "0/0").split("/")),
        channels=int(a["channels"]) if a else 0,
        sound=float((a or {}).get("duration") or d.get("format", {}).get("duration") or 0),
        timecode=tc,
    )


def frames(tc, base):
    """Frame number of a timecode. A semicolon means drop-frame: some numbers are skipped each minute, except every tenth."""
    h, m, s, f = map(int, re.split(r"[:;.]", tc))
    mins = h * 60 + m
    drop = round(base / 15) if re.search(r"[;.]", tc) else 0
    return (mins * 60 + s) * base + f - drop * (mins - mins // 10)


def timeline(name, m, file="Timeline.xml", song=None, markers=(), size=None):
    """Final Cut 7 XML, which free and Studio versions of Resolve both import. It points at the originals, nothing is re-encoded."""
    info = {c["file"]: probe(c["file"]) for c in m["clips"]}
    vids = [info[c["file"]] for c in m["clips"] if c["kind"] == "video"] or list(info.values())
    tall = sum(i["h"] > i["w"] for i in vids) * 2 > len(vids)
    W, H = size or ((1080, 1920) if tall else (1920, 1080))
    base, ntsc, real = rate_of(vids)
    origin = round(song["start"] * real) if song else 0  # the song starts on a whole frame, and every other time is counted from there

    def el(p, tag, text=None, **kw):
        n = E.SubElement(p, tag, **kw)
        if text is not None:
            n.text = str(text)
        return n

    def rate(p, tb, nt):
        r = el(p, "rate")
        el(r, "timebase", tb)
        el(r, "ntsc", "TRUE" if nt else "FALSE")

    def timecode(p, tb, nt, tc):  # Resolve refuses the whole timeline ("Operation canceled") when a file has none
        t = el(p, "timecode")
        rate(t, tb, nt)
        el(t, "string", tc)
        el(t, "frame", frames(tc, tb))
        el(t, "displayformat", "DF" if re.search(r"[;.]", tc) else "NDF")

    def dips(ducks, n, ramp):
        """Points in decibels for music that steps back under talking or a natural sound, and comes back."""
        parts = []
        for a, b, db in sorted(ducks):
            if parts and a - parts[-1][1] <= 3 * ramp:
                parts[-1][1:] = [max(b, parts[-1][1]), min(db, parts[-1][2])]  # close together: stay down
            else:
                parts.append([a, b, db])
        k = {}
        for a, b, db in parts:
            if a > ramp:
                k[a - ramp] = 0
            k[max(0, a)] = db
            k[min(n - 1, b)] = db
            if b + ramp < n - 1:
                k[b + ramp] = 0
        return k

    def level(x, db, n, fade, end=0, extra=None):  # editable volume with short fades; the recording itself is not changed
        fx = el(el(x, "filter"), "effect")
        for k, v in (
            ("name", "Audio Levels"),
            ("effectid", "audiolevels"),
            ("effectcategory", "audiolevels"),
            ("effecttype", "audiolevels"),
            ("mediatype", "audio"),
        ):
            el(fx, k, v)
        p = el(fx, "parameter", authoringApp="PremierePro")
        g = round(10 ** (db / 20), 5) if db > -60 else 0
        a = int(x.find("in").text)
        for k, v in (("parameterid", "level"), ("name", "Level"), ("valuemin", 0), ("valuemax", 3.98109), ("value", g)):
            el(p, k, v)
        if extra:
            k = {t: g * 10 ** (v / 20) for t, v in extra.items()}
            if end:
                e = n - 1 - end
                low = next((extra[t] for t in sorted(extra, reverse=True) if t <= e), 0)
                k = {t: v for t, v in k.items() if t < e}
                for q, v in ((0, 1), (0.5, 0.5), (0.75, 0.25), (0.9, 0.1), (1, 0.001)):
                    k[e + round(end * q)] = g * 10 ** (low / 20) * v
            for t in sorted(k):
                q = el(p, "keyframe")
                el(q, "when", a + t)
                el(q, "value", round(k[t], 6))
        elif g and (fade or end):
            curve = ((0, 1), (0.5, 0.5), (0.75, 0.25), (0.9, 0.1), (1, 0.001))
            k = {}  # Resolve moves evenly in decibels and falls off a cliff at zero, so a natural fade needs a few points
            for q, v in curve:
                k[n - 1 - round((end or fade) * (1 - q))] = v
                (fade and k.setdefault(round(fade * (1 - q)), v))
            for t in sorted(k):
                q = el(p, "keyframe")
                el(q, "when", a + t)
                el(q, "value", round(g * k[t], 6))

    root = E.Element("xmeml", version="5")
    seq = el(root, "sequence", id="fieldnotes")
    el(seq, "name", m["name"])
    total = el(seq, "duration")
    rate(seq, base, ntsc)
    timecode(seq, base, ntsc, "01:00:00:00")
    media = el(seq, "media")
    video = el(media, "video")
    sc = el(el(video, "format"), "samplecharacteristics")
    rate(sc, base, ntsc)
    el(sc, "width", W)
    el(sc, "height", H)
    el(sc, "pixelaspectratio", "square")
    vt = el(video, "track")
    audio = el(media, "audio")
    at = el(audio, "track")
    pos, known, placed = 0, {}, []
    for i, c in enumerate(m["clips"]):
        f = info[c["file"]]
        still = c["kind"] == "photo"
        n = max(1, round((4 if still else c["end"] - c["start"]) * real))
        a = 0 if still else round(c["start"] * real)
        length = n if still else round(f["duration"] * real)
        if "at" in c:  # planned against a song: absolute places, so rounding never adds up
            fr = lambda t: round((song["start"] + t) * real) - origin
            pos = fr(c["at"])
            n = fr(c["to"]) - pos
            if c.get("sync"):
                a = round(c["sync"]["clip_time"] * real) - (fr(c["sync"]["at"]) - pos)  # the visual moment decides, not the cut
            if c.get("speed", 1) != 1:
                v = c["speed"]
                length = int(length / v)
                a = round((c["sync"]["clip_time"] / v if c.get("sync") else c["start"] / v) * real) - (
                    (fr(c["sync"]["at"]) - pos) if c.get("sync") else 0
                )  # a slowed clip is counted in slowed frames
            a = max(0, min(a, length - n))
            placed.append(
                dict(
                    start=pos,
                    end=pos + n,
                    clip_in=a,
                    length=length,
                    **(
                        {"moment": pos + round(c["sync"]["clip_time"] / c.get("speed", 1) * real) - a, "music": fr(c["sync"]["at"])}
                        if c.get("sync")
                        else {}
                    ),
                )
            )
        for track, kind in ((vt, "video"), (at, "audio")):
            if kind == "audio" and (still or not f["channels"] or c.get("speed", 1) != 1):  # slow sound is never wanted
                continue
            x = el(track, "clipitem", id=f"{kind}-{i}")
            el(x, "name", Path(c["file"]).name)
            el(x, "duration", length)
            rate(x, base, ntsc)
            for tag, v in (("start", pos), ("end", pos + n), ("in", a), ("out", a + n)):
                el(x, tag, v)
            fid = known.get(c["file"])
            node = el(x, "file", id=fid or f"file-{i}")
            if not fid:
                known[c["file"]] = f"file-{i}"
                el(node, "name", Path(c["file"]).name)
                el(node, "pathurl", Path(c["file"]).as_uri().replace("file:///", "file://localhost/"))
                fr = (base, ntsc) if still else (round(f["fps"]), abs(f["fps"] - round(f["fps"])) > 0.005)
                # A photo is one frame long. With more, Resolve takes IMG_1234.HEIC for a numbered image sequence and shows it offline.
                rate(node, *fr)
                el(node, "duration", 1 if still else max(1, round(f["duration"] * f["fps"])))
                timecode(node, *fr, f["timecode"])
                fm = el(node, "media")
                cs = el(el(fm, "video"), "samplecharacteristics")
                el(cs, "width", f["w"])
                el(cs, "height", f["h"])
                if f["channels"]:
                    el(el(fm, "audio"), "channelcount", f["channels"])
            if kind == "video" and c.get("speed", 1) != 1:
                q = el(x, "filter")
                el(q, "enabled", "TRUE")
                el(q, "start", 0)
                el(q, "end", length)
                fx = el(q, "effect")
                for k, v in (
                    ("name", "Time Remap"),
                    ("effectid", "timeremap"),
                    ("effectcategory", "motion"),
                    ("effecttype", "motion"),
                    ("mediatype", "video"),
                ):
                    el(fx, k, v)
                for k, v in (("variablespeed", 0), ("speed", round(c["speed"] * 100, 3)), ("reverse", "FALSE"), ("frameblending", "FALSE")):
                    o = el(fx, "parameter", authoringApp="PremierePro")
                    el(o, "parameterid", k)
                    el(o, "name", k)
                    el(o, "value", v)
            if kind == "video" and c.get(
                "frame"
            ):  # a closer, level or centred picture. Points on the path say which spot of the picture belongs in the middle, and when
                fx = el(el(x, "filter"), "effect")
                for k, v in (
                    ("name", "Basic Motion"),
                    ("effectid", "basic"),
                    ("effectcategory", "motion"),
                    ("effecttype", "motion"),
                    ("mediatype", "video"),
                ):
                    el(fx, k, v)
                z, turn, path = framing(c["frame"], W, H)
                for k, v, lo, hi in (("scale", round(z * 100, 3), 0, 1000), ("rotation", turn, -8640, 8640)):
                    o = el(fx, "parameter", authoringApp="PremierePro")
                    for q in (("parameterid", k), ("name", k.capitalize()), ("valuemin", lo), ("valuemax", hi), ("value", v)):
                        el(o, *q)
                o = el(fx, "parameter", authoringApp="PremierePro")
                el(o, "parameterid", "center")
                el(o, "name", "Center")

                def spot(p, x, y):
                    v = el(p, "value")
                    el(v, "horiz", round(x, 6))
                    el(v, "vert", round(y, 6))

                spot(o, *path[0][1:])
                if len(path) > 1:
                    for t, px, py in path:
                        q = el(o, "keyframe")
                        el(q, "when", round(t / c.get("speed", 1) * real))
                        spot(q, px, py)
            if kind == "audio" and "db" in c:
                level(x, c["db"], n, min(4, n // 4))
            st = el(x, "sourcetrack")
            el(st, "mediatype", kind)
            el(st, "trackindex", 1)
            for k2 in ("video", "audio"):
                if k2 == "video" or (f["channels"] and not still and c.get("speed", 1) == 1):
                    l = el(x, "link")
                    el(l, "linkclipref", f"{k2}-{i}")
                    el(l, "mediatype", k2)
            if kind == "video" and c.get("description"):
                el(el(x, "comments"), "mastercomment1", c["description"][:200])
        pos += n
    if (
        m.get("fade_out") and placed
    ):  # the last picture goes to black, as opacity points on the clip (Resolve takes a dissolve to nothing but does not show it)
        w = placed[-1]["end"] - placed[-1]["start"]
        n = min(round(m["fade_out"] * real), w - 1)
        a = placed[-1]["clip_in"]
        fx = el(el(vt.findall("clipitem")[-1], "filter"), "effect")
        for k, v in (
            ("name", "Opacity"),
            ("effectid", "opacity"),
            ("effectcategory", "motion"),
            ("effecttype", "motion"),
            ("mediatype", "video"),
        ):
            el(fx, k, v)
        o = el(fx, "parameter", authoringApp="PremierePro")
        for k, v in (("parameterid", "opacity"), ("name", "opacity"), ("valuemin", 0), ("valuemax", 100), ("value", 100)):
            el(o, k, v)
        for t, v in ((w - 1 - n, 100), (w - 1, 0)):
            q = el(o, "keyframe")
            el(q, "when", a + t)
            el(q, "value", v)
    if song:
        t2 = el(audio, "track")
        x = el(t2, "clipitem", id="music")
        f = probe(song["file"])
        el(x, "name", Path(song["file"]).name)
        length = int(f["sound"] * real)
        el(x, "duration", length)
        rate(x, base, ntsc)
        for tag, v in (("start", 0), ("end", pos), ("in", origin), ("out", origin + pos)):
            el(x, tag, v)
        node = el(x, "file", id="music-file")
        el(node, "name", Path(song["file"]).name)
        el(node, "pathurl", Path(song["file"]).as_uri().replace("file:///", "file://localhost/"))
        rate(node, base, ntsc)
        el(node, "duration", length)
        timecode(node, base, ntsc, "00:00:00:00")
        au = el(el(node, "media"), "audio")
        el(au, "channelcount", f["channels"])
        st = el(x, "sourcetrack")
        el(st, "mediatype", "audio")
        el(st, "trackindex", 1)
        fr = lambda t: round((song["start"] + t) * real) - origin
        extra = dips([(fr(a), fr(b), db) for a, b, db in song.get("ducks", [])], pos, round(0.3 * real))
        if song.get("fade") or extra:
            level(x, 0, pos, 0, round(song.get("fade", 0) * real), extra)
    for k in markers:
        q = el(seq, "marker")
        el(q, "name", k["name"])
        el(q, "comment", k["note"])
        el(q, "in", round(((song or {}).get("start", 0) + k["at"]) * real) - origin)
        el(q, "out", -1)
    total.text = str(pos)
    E.indent(root)
    out = folder(name) / file
    out.write_bytes(b'<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE xmeml>\n' + E.tostring(root))
    return dict(file=str(out), base=base, ntsc=ntsc, fps=real, origin=origin, frames=pos, placed=placed, size=[W, H], info=info)


def framing(f, W, H):
    """Zoom, turn (degrees, clockwise) and moves (share of the frame) for one shot. Never so far that a black edge shows."""
    z = f.get("zoom", 1)
    a = math.radians(f.get("turn", 0))
    out = []
    for t, x, y in f.get("path") or [[0, 0.5, 0.5]]:
        dx, dy = (0.5 - x) * z * W, (0.5 - y) * z * H
        dx, dy = dx * math.cos(a) - dy * math.sin(a), dx * math.sin(a) + dy * math.cos(a)
        s = 1.0  # pull back towards the middle until all four corners are covered
        while s > 0 and any(
            abs((cx - dx * s) * math.cos(a) + (cy - dy * s) * math.sin(a)) > z * W / 2 + 0.01
            or abs(-(cx - dx * s) * math.sin(a) + (cy - dy * s) * math.cos(a)) > z * H / 2 + 0.01
            for cx in (-W / 2, W / 2)
            for cy in (-H / 2, H / 2)
        ):
            s -= 0.02
        out.append((t, dx * max(0, s) / W, dy * max(0, s) / H))
    return z, f.get("turn", 0), out


def rate_of(vids):
    fast = sorted(round(i["fps"]) for i in vids)[len(vids) // 2]
    base = 24 if fast == 24 else 25 if fast in (25, 50) else 30
    ntsc = base != 25 and any(abs(i["fps"] - round(i["fps"])) > 0.005 for i in vids)
    return base, ntsc, base / 1.001 if ntsc else base


COLORS = dict(
    Section="Blue", Climax="Red", Drop="Red", Build="Yellow", Pause="Cyan", Reveal="Green", Sound="Purple", Check="Pink", Transition="Lemon"
)


def stamp(n, base):
    return f"{1 + n // (3600 * base):02}:{n // (60 * base) % 60:02}:{n // base % 60:02}:{n % base:02}"


def clean(t):
    return re.sub(r"[|\r\n]+", " ", str(t))


def make_markers(d, m):
    """What is worth a flag on the timeline, in seconds from the start of the video."""
    r0, end = d["settings"]["music_start"], d["check"]["seconds"]
    out = []

    def add(t, kind, text, note):
        if -0.02 <= t < end - 0.05:
            out.append(dict(at=round(max(0, t), 3), kind=kind, name=clean(text)[:60], note=clean(note)[:240]))

    for s in m["sections"]:
        if s["end"] - r0 > 0.3:
            add(max(0, s["start"] - r0), "Section", f"Section: {s['name']}", f"{s['level']} energy, {s['trend']}. Good for: {s['visuals']}")
    for r in m["ramps"]:
        if r["kind"] == "crescendo":
            add(r["start"] - r0, "Build", "Build starts", f"Grows {r['db']:.0f} dB until {r['end'] - r0:.1f} s")
    for c in m["climaxes"]:
        add(c["time"] - r0, "Climax", "Climax", f"{c['how']}, about {c['confidence']:.0%} sure")
    for x in m["drops"]:
        if not any(abs(x["time"] - c["time"]) < 0.5 for c in m["climaxes"]):
            add(x["time"] - r0, "Drop", "Drop", f"Sudden lift of {x['db']:.0f} dB")
    for x in m["pauses"]:
        add(x["start"] - r0, "Pause", "Pause", f"The music stops for {x['seconds']:.1f} s. Room for natural sound")
    for s in d["shots"]:
        y = s.get("sync")
        a = s["audio"]
        if y:
            add(
                y["at"],
                "Reveal",
                f"Shot {s['n']}: {core.plain(y['visual'])}",
                f"Meant to land on the {y['music']}. About {y['confidence']:.0%} sure, within {y['plus_minus']:.2f} s",
            )
        if a["use"] in ("feature", "speech"):
            add(s["start"] + 0.1, "Sound", f"Shot {s['n']}: natural sound", a["note"])
        if s.get("review"):
            add(s["start"] + 0.2, "Check", f"Shot {s['n']}: please check", s["review"])
        if y and y["plus_minus"] > 0.3:
            add(s["start"] + 0.2, "Check", f"Shot {s['n']}: check the timing", f"This moment may be off by up to {y['plus_minus']:.1f} s")
        if s["transition"] != "cut":
            add(s["start"] + 0.05, "Transition", f"Shot {s['n']}: transition", s["transition"])
    seen, keep = set(), []
    for k in sorted(out, key=lambda k: k["at"]):  # Resolve allows one marker a frame
        while round(k["at"], 2) in seen:
            k["at"] = round(k["at"] + 0.07, 3)
        seen.add(round(k["at"], 2))
        keep.append(k)
    return keep


def export_sequence(project, worker, say=lambda m: None, version=None):
    """One version of a music sequence as a Resolve timeline: clips on V1 and A1, the song on A2, markers, and a list of what was meant."""
    import sequence

    d = sequence.load(project, version)
    song = sequence.song(d)
    v = d["version"]
    r = sequence.check(d["settings"], song, d["shots"])
    if not r["ok"]:
        raise ValueError("This version has problems: " + "; ".join(r["problems"][:3]))
    home = folder(project)
    m = manifest(project, sequence=True)
    if not m.get("sequence"):
        raise ValueError(f"There is already a project named {project}. It stays as it is. Pick another name.")
    src = Path(d["settings"]["music"])
    if not src.exists():
        raise ValueError(f"The music file is gone: {src.name}")
    c = core.db()
    clips = []
    for i, s in enumerate(d["shots"]):
        say(f"Getting original {i + 1} of {len(d['shots'])}")
        row = c.execute(ROW, (s["id"],)).fetchone()
        path = fetch(project, m, row, worker)
        why = "this is a photo" if row["kind"] != "video" else still(probe(path))  # looked at again, right before it goes in
        if why:
            raise ValueError(f"Shot {s['n']}: {why}")
        clips.append(
            dict(
                id=s["id"],
                asset=s["asset"],
                file=path,
                kind="video",
                start=s["clip_in"],
                end=s["clip_out"],
                at=s["start"],
                to=s["end"],
                sync=s.get("sync"),
                speed=s.get("speed", 1),
                frame=s.get("frame"),
                db=s["audio"]["db"],
                description=f"{s['n']}. {s['description']}",
            )
        )
    say("Writing the timeline")
    wav = home / f"Music {d['song'][:6]}.wav"
    if not wav.exists():  # MP3 and AAC carry hidden silence that editors skip differently. A plain WAV is the same everywhere.
        t = wav.with_suffix(".part.wav")
        subprocess.run(
            [
                music_tool("ffmpeg"),
                "-v",
                "error",
                "-nostdin",
                "-y",
                "-i",
                str(src),
                "-map",
                "0:a:0",
                "-ar",
                "48000",
                "-c:a",
                "pcm_s24le",
                str(t),
            ],
            check=True,
            capture_output=True,
        )
        t.replace(wav)
    marks = make_markers(d, song)
    base_name = f"Timeline v{v}"
    cut_off = song["seconds"] - d["settings"]["music_start"] - d["check"]["seconds"] > 1.5
    peaks = [
        x["time"] - d["settings"]["music_start"] for x in song["climaxes"] + song["drops"]
    ]  # the music never steps back at its own big moment
    ducks = [
        (s["start"], s["end"], s["audio"]["duck"])
        for s in d["shots"]
        if s["audio"].get("duck") and not any(s["start"] - 0.3 <= t <= s["end"] + 0.3 for t in peaks)
    ]
    t = timeline(
        project,
        dict(name=f"{project} v{v}", clips=clips, fade_out=d["settings"].get("fade_out")),
        base_name + ".xml",
        dict(ducks=ducks, file=str(wav), start=d["settings"]["music_start"], fade=(d["settings"].get("fade_out") or 1.0) if cut_off else 0),
        marks,
        sequence.ASPECTS[d["settings"]["aspect"]],
    )
    m["clips"] = m.get("clips") or []
    save(project, m)
    lines = [f"TITLE: {clean(project)} v{v} markers", "FCM: NON-DROP FRAME", ""]
    for i, k in enumerate(marks):
        a = round((d["settings"]["music_start"] + k["at"]) * t["fps"]) - t["origin"]
        lines += [
            f"{i + 1:03}  001      V     C        {stamp(a, t['base'])} {stamp(a + 1, t['base'])} {stamp(a, t['base'])} {stamp(a + 1, t['base'])}",
            f" {k['note']} |C:ResolveColor{COLORS[k['kind']]} |M:{k['name']} |D:1",
            "",
        ]
    (home / f"{base_name} markers.edl").write_text("\n".join(lines))
    proof = verify(t, d)
    (home / f"{base_name} plan.json").write_text(
        json.dumps(
            dict(
                sequence.brief(d, True),
                markers=marks,
                title=d["settings"].get("title"),
                export=dict(fps=t["fps"], frames=t["frames"], proof=proof),
            ),
            indent=1,
            ensure_ascii=False,
        )
    )
    return dict(
        project=project,
        version=v,
        folder=str(home),
        timeline=t["file"],
        markers=str(home / f"{base_name} markers.edl"),
        plan=str(home / f"{base_name} plan.json"),
        proof=proof,
        next="In Resolve: a new project, File > Import > Timeline, pick the timeline. If markers are missing: right-click the timeline in the Media Pool > Timelines > Import > Timeline Markers from EDL, and pick the markers file.",
    )


def music_tool(name):
    import music

    return music.tool(name)


def verify(t, d):
    """Reads the written file back and compares it with the plan."""
    root = E.parse(t["file"]).getroot()  # nosec B314 # noqa: S314 - our own file, written a moment ago
    v = root.findall(".//video/track/clipitem")
    g = lambda x, k: int(x.find(k).text)
    r0, fps = d["settings"]["music_start"], t["fps"]
    bad, off = [], []
    end = 0
    for x, s, p in zip(v, d["shots"], t["placed"]):
        if g(x, "start") != end:
            bad.append(f"Shot {s['n']}: gap or overlap")
        end = g(x, "end")
        if g(x, "out") - g(x, "in") != g(x, "end") - g(x, "start"):
            bad.append(f"Shot {s['n']}: speed change")
        if g(x, "in") < 0 or g(x, "out") > g(x, "duration"):
            bad.append(f"Shot {s['n']}: past the end of the recording")
        off.append(abs((g(x, "start") + t["origin"]) / fps - (r0 + s["start"])))
        if s.get("sync"):
            off.append(
                abs(
                    (g(x, "start") + s["sync"]["clip_time"] / s.get("speed", 1) * fps - g(x, "in") + t["origin"]) / fps
                    - s["sync"]["music_time"]
                )
            )
    if len(v) != len(d["shots"]):
        bad.append("Some shots are missing")
    if any(i["duration"] < 0.2 or not i["video"] for i in t["info"].values()):
        bad.append("A file is not a video")
    return dict(
        ok=not bad,
        problems=bad,
        largest_error_frames=round(max(off, default=0) * fps, 2),
        fps=round(fps, 3),
        size=t["size"],
        shots=len(v),
        photos=0,
        music_track="A2",
    )


def projects():
    root = Path(core.settings()["projects_dir"]).expanduser()
    out = []
    for f in sorted(root.glob("*/" + MANIFEST)) if root.is_dir() else []:
        m = json.loads(f.read_text())
        live = [x for x in m["files"].values() if Path(x["path"]).exists()]
        out.append(
            dict(name=f.parent.name, folder=str(f.parent), clips=len(m["clips"]), files=len(live), bytes=sum(x["size"] for x in live))
        )
    return out


def cleanup(name, confirm=False):
    """Deletes only the copies Fieldnotes made for this project, and only if they were not changed since."""
    d = folder(name)
    m = load(name)
    go, keep = [], []
    for k, x in m["files"].items():
        p = Path(x["path"])
        if not p.exists():
            continue
        st = p.stat()
        inside = p.resolve().parent == (d / "Media").resolve()
        home = core.db().execute("SELECT missing FROM assets WHERE uid=?", (x["uid"],)).fetchone()
        why = (
            "not in this project's Media folder"
            if not inside
            else "the file was changed"
            if st.st_size != x["size"] or abs(st.st_mtime - x["mtime"]) > 1
            else "the original is no longer in its library"
            if not home or home["missing"]
            else None
        )
        (keep.append(dict(file=p.name, reason=why)) if why else go.append((k, p, st.st_size)))
    size = sum(g[2] for g in go)
    if not confirm:
        return dict(
            would_delete=[g[1].name for g in go],
            bytes=size,
            kept=keep,
            next="Nothing was deleted. Ask the person whether the edit is finished and exported, then call again with confirm=true.",
        )
    for k, p, _ in go:
        p.unlink()
        m["files"].pop(k)
    save(name, m)
    return dict(deleted=len(go), bytes=size, kept=keep)
