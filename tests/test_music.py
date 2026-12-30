"""Music sequences: test sounds and test clips with known answers. No real song and no real footage is used here."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

WORK = Path(tempfile.mkdtemp(prefix="fieldnotes-music-"))
os.environ["FIELDNOTES_DATA"] = str(WORK / "data")
(WORK / "data").mkdir()
ENG = os.environ.get("ENG") or str(Path(__file__).parents[1] / "engine")
sys.path.insert(0, ENG)
import anchors
import core
import music
import pipeline
import resolve
import search
import sequence
from xml.etree import ElementTree as E

SR, W, H = 48000, 180, 320
core.setup()
core.set_setting("projects_dir", str(WORK / "projects"))
core.set_setting("min_free_gb", 1)
c = core.db()
worker = None


# ---- sounds ----
def z(s):
    return np.zeros(int(s * SR))


def hit(x, t, a=0.6, f=0, d=0.05):
    i = int(t * SR)
    k = np.arange(int(d * 6 * SR)) / SR
    s = (np.sin(2 * np.pi * f * k) if f else np.random.default_rng(int(t * 1000)).normal(size=len(k)) * 0.4) * np.exp(-k / d) * a
    m = min(len(s), len(x) - i)
    if m > 0:
        x[i : i + m] += s[:m]


def tone(s, a, f=220):
    k = np.arange(int(s * SR)) / SR
    return a * (np.sin(2 * np.pi * f * k) + 0.4 * np.sin(3 * np.pi * f * k))


def save(name, x):
    p = WORK / f"{name}.wav"
    w = wave.open(str(p), "wb")
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(SR)
    w.writeframes((np.clip(x, -1, 1) * 32000).astype("<i2").tobytes())
    w.close()
    return str(p)


def song():
    """Quiet, a build from 8, first peak at 16, breakdown at 28, second peak at 36, fade from 46 to 52."""
    x = z(54)
    g = np.interp(
        np.arange(len(x)) / SR, [0, 8, 16, 16.01, 28, 28.01, 36, 36.01, 46, 53], [0.05, 0.05, 0.13, 0.4, 0.4, 0.06, 0.06, 0.5, 0.5, 0]
    )
    x += tone(54, 1)[: len(x)] * g * 0.6
    for i in range(106):
        t = i * 0.5
        if 16 <= t < 28 or 36 <= t < 46:
            hit(x, t, 0.35, 0, 0.04)
            (i % 2 == 0) and hit(x, t, 0.8, 55, 0.15)
        elif 8 <= t < 16:
            hit(x, t, 0.03 + 0.15 * (t - 8) / 8, 0, 0.03)
    return x * 0.8


# ---- clips ----
def texture(w, h, seed, blob):
    r = np.random.default_rng(seed)
    s = r.uniform(-1, 1, (h // blob + 3, w // blob + 3, 3))
    y, x = np.linspace(0, s.shape[0] - 1.01, h), np.linspace(0, s.shape[1] - 1.01, w)
    a, b = y.astype(int), x.astype(int)
    p, q = (y - a)[:, None, None], (x - b)[None, :, None]
    m = s[a][:, b] * (1 - p) * (1 - q) + s[a + 1][:, b] * p * (1 - q) + s[a][:, b + 1] * (1 - p) * q + s[a + 1][:, b + 1] * p * q
    return np.clip(r.uniform(0.3, 0.6, 3) + m * 0.35 + r.normal(0, 0.03, (h, w, 3)), 0, 1)


def clip(i):
    """Every third clip opens up at 3.0 s, pans from 2 to 4 s, or changes view at 3.7 s. Frame rates are mixed."""
    kind, fps, n = ("wall", "pan", "switch")[i % 3], ("30", "24000/1001", "60", "25", "30000/1001", "24", "50", "60000/1001")[i % 8], 8
    rate = eval(fps)
    view, near, big = texture(W, H, 100 + i, 40), texture(W, H, 200 + i, 8) * 0.3, texture(W * 3, H, 300 + i, 40)
    r = np.random.default_rng(i)
    p = WORK / "media" / f"clip{i:02}.mov"
    q = subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{W}x{H}",
            "-r",
            fps,
            "-i",
            "-",
            "-f",
            "lavfi",
            "-i",
            f"sine=f={300 + i * 20}:d={n}:r=48000",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(p),
        ],
        stdin=subprocess.PIPE,
    )
    for k in range(int(n * rate)):
        t = k / rate
        if kind == "wall":
            o = int(np.clip((t - 2.8) / 0.4, 0, 1) * W)
            f = view.copy()
            f[:, : W - o] = near[:, o:]
        elif kind == "pan":
            o = int(np.clip((t - 2) / 2, 0, 1) * W)
            f = big[:, o : o + W]
        else:
            f = near if t < 3.7 else view
        q.stdin.write((np.clip(f + r.normal(0, 0.012, f.shape), 0, 1) * 255).astype("u1").tobytes())
    q.stdin.close()
    q.wait()
    return str(p)


def setUpModule():
    global worker
    (WORK / "media").mkdir()
    with ThreadPoolExecutor(5) as ex:
        list(ex.map(clip, range(18)))
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-loop",
            "1",
            "-i",
            "-",
            "-t",
            "8",
            "-r",
            "30",
            "-pix_fmt",
            "yuv420p",
            str(WORK / "media" / "frozen.mov"),
        ],
        input=subprocess.run(
            ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"testsrc=s={W}x{H}", "-frames:v", "1", "-f", "image2pipe", "-c:v", "png", "-"],
            capture_output=True,
        ).stdout,
        check=True,
    )
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"testsrc=s={W}x{H}", "-frames:v", "1", str(WORK / "media" / "photo.jpg")],
        check=True,
    )
    src = c.execute("INSERT INTO sources(kind,name,path) VALUES('folder','media',?)", (str(WORK / "media"),)).lastrowid

    def add(name, kind, n, words, place="Testville"):
        a = c.execute(
            "INSERT INTO assets(uid,source_id,ref,filename,kind,created,day,country,place,duration,width,height,audio,native_v,speech_v,caption_v,embed_v,sound_v,event_id) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,1,1,1,1,1,?)",
            (
                name,
                src,
                name,
                name,
                kind,
                1e9 + n * 3600,
                "2026-01-01",
                "Nowhere",
                place,
                8.0 if kind == "video" else 0,
                W,
                H,
                json.dumps(dict(clipping=0)),
                1 + n // 4,
            ),
        ).lastrowid
        s = c.execute(
            "INSERT INTO segments(asset_id,idx,start,end,description,environment,shot,quality,cinematic,emotion,roles,people,daytime) VALUES(?,0,0,?,?,?,?,?,?,.4,?,?,?)",
            (
                a,
                8.0 if kind == "video" else 0,
                words,
                ("beach", "city", "forest")[n % 3],
                ("wide", "medium", "close-up")[n % 3],
                0.7,
                0.5 + 0.02 * n if kind == "video" else 1,
                json.dumps(["reveal", "b_roll"] if n % 2 else ["human_moment", "closing"]),
                n % 2,
                "day",
            ),
        ).lastrowid
        c.execute("INSERT INTO words(rowid,seen,speech,place,feel) VALUES(?,?,'',?,'')", (s, words, f"{place} Nowhere"))
        return s

    for i in range(18):
        add(f"clip{i:02}.mov", "video", i, f"test view number {i}", "Oldtown" if i in (4, 9) else "Testville")
    add("frozen.mov", "video", 18, "frozen thing")
    add("photo.jpg", "photo", 19, "beautiful photo test view")
    c.commit()
    worker = pipeline.Worker()


def tearDownModule():
    worker.close()
    search.embed_query.close()
    shutil.rmtree(WORK)


class Songs(unittest.TestCase):
    def test_steady_and_changing_tempo(self):
        x = z(24)
        b = [0.5 + i * 0.5 for i in range(46)]
        [hit(x, t, 0.6) for t in b]
        m = music.read(save("steady", x))
        self.assertAlmostEqual(m["bpm"], 120, delta=0.5)
        self.assertGreater(np.mean([min(abs(q - t) for q in m["beats"]) < 0.033 for t in b]), 0.97)
        x, b, t = z(32), [], 0.5
        while t < 31:
            b.append(t)
            t += 0.6 if t < 16 else 60 / 140
        [hit(x, t, 0.6) for t in b]
        m = music.read(save("change", x))
        k = m["tempo_changes"]
        self.assertEqual(len(k), 2)
        self.assertAlmostEqual(k[1]["start"], 16, delta=1)
        self.assertAlmostEqual(k[0]["bpm"], 100, delta=1.5)
        self.assertAlmostEqual(k[1]["bpm"], 140, delta=1.5)

    def test_shape_of_a_song(self):
        m = music.read(save("song", song()))
        tops = [q["time"] for q in m["climaxes"]]
        for want in (16, 36):
            self.assertLess(min(abs(t - want) for t in tops), 0.05, tops)
        self.assertTrue(any(r["kind"] == "crescendo" and r["end"] > 13 for r in m["ramps"]))
        q = sequence.section_at(m, 4)
        self.assertLess(q["energy"], sequence.section_at(m, 20)["energy"])
        self.assertLess(sequence.section_at(m, 32)["energy"], sequence.section_at(m, 40)["energy"])

    def test_pauses(self):
        x = z(24)
        [hit(x, 0.5 * i, 0.6) for i in range(1, 47) if not 10 <= 0.5 * i < 12]
        m = music.read(save("pause", x))
        self.assertTrue(any(abs(p["end"] - 12) < 0.1 and p["seconds"] > 1 for p in m["pauses"]), m["pauses"])

    def test_nothing_is_made_up(self):
        """No beat, silence, and a slow swell must not get a beat grid."""
        k = np.arange(SR * 20) / SR
        pad = sum(np.sin(2 * np.pi * f * k + 3 * np.sin(0.07 * k * q)) for q, f in enumerate((110, 165, 220, 277))) * 0.1
        for n, x in dict(pad=pad, silence=z(12), swell=tone(20, 1) * np.linspace(0.02, 0.7, SR * 20)).items():
            m = music.read(save(n, x))
            self.assertEqual((m["beats"], m["bars"]), ([], []), n)
        self.assertTrue(any(r["kind"] == "crescendo" for r in m["ramps"]))
        self.assertEqual(music.read(str(WORK / "silence.wav"))["climaxes"], [])

    def test_sharp_hits(self):
        x = z(16)
        p = [2.137, 5.5, 9.81, 13.333]
        [hit(x, t, 0.9, 0, 0.01) for t in p]
        h = [q[0] for q in music.read(save("sharp", x))["hits"]]
        for t in p:
            self.assertLess(min(abs(q - t) for q in h), 0.004)

    def test_formats_and_cache(self):
        w = save("fmt", song())
        base = [q["time"] for q in music.get(w)["climaxes"]]
        for e in ("mp3", "m4a", "flac"):
            f = str(WORK / f"fmt.{e}")
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", w, f], check=True)
            self.assertLess(max(min(abs(t - q["time"]) for q in music.get(f)["climaxes"]) for t in base[:2]), 0.06, e)
        self.assertEqual(c.execute("SELECT count(*) FROM music WHERE path=?", (w,)).fetchone()[0], 1)
        music.get(w)
        self.assertEqual(c.execute("SELECT count(*) FROM music WHERE path=?", (w,)).fetchone()[0], 1)
        with self.assertRaises(Exception):
            music.get(str(WORK / "none.mp3"))


class Moments(unittest.TestCase):
    def test_known_moments(self):
        ids = [
            r[0]
            for r in c.execute(
                "SELECT s.id FROM segments s JOIN assets a ON a.id=s.asset_id WHERE a.filename LIKE 'clip%' ORDER BY a.filename LIMIT 6"
            )
        ]
        r = anchors.refine(ids, worker)
        self.assertEqual(r["failed"], {})
        near = lambda i, kinds: min(
            (abs(n["t"] - t) for n in anchors.of(i) for k, t in kinds if n["kind"] == k and n["confidence"] >= 0.5), default=9
        )
        for i in (0, 3):
            self.assertLess(near(ids[i], [("obstruction_clear", 3), ("reveal", 3)]), 0.15, anchors.of(ids[i]))
        for i in (1, 4):
            self.assertLess(near(ids[i], [("movement_start", 2)]), 0.2)
            self.assertLess(near(ids[i], [("movement_end", 4)]), 0.25)
        for i in (2, 5):
            self.assertLess(
                near(ids[i], [("obstruction_clear", 3.7), ("reveal", 3.7), ("composition_change", 3.7)]), 0.1, anchors.of(ids[i])
            )
        self.assertEqual(anchors.refine(ids, worker)["read"], 0)  # kept, not read twice

    def test_frozen_picture_is_noticed(self):
        i = c.execute("SELECT s.id FROM segments s JOIN assets a ON a.id=s.asset_id WHERE filename='frozen.mov'").fetchone()[0]
        anchors.refine([i], worker)
        self.assertGreater(anchors.trace(i).frozen(), 0.9)


class Sequences(unittest.TestCase):
    @classmethod
    def setUpClass(k):
        k.song = save("main", song())
        k.d = sequence.make(dict(project="Film", music=k.song, place="Nowhere", duration=40, music_start=6), worker)

    def sound(self, d):
        """What must hold for every sequence."""
        t, seen = 0, set()
        for s in d["shots"]:
            r = c.execute(
                "SELECT a.kind,a.duration,a.filename FROM segments s JOIN assets a ON a.id=s.asset_id WHERE s.id=?", (s["id"],)
            ).fetchone()
            self.assertEqual(r["kind"], "video")
            self.assertNotEqual(r["filename"], "frozen.mov")
            self.assertAlmostEqual(s["start"], t, 2)
            t = s["end"]
            self.assertGreaterEqual(s["clip_in"], 0)
            self.assertLessEqual(s["clip_out"], r["duration"])
            self.assertNotIn(s["asset"], seen)
            seen.add(s["asset"])
        self.assertTrue(d["check"]["ok"], d["check"])
        return t

    def test_moments_land_on_the_peaks(self):
        self.sound(self.d)
        got = {round(s["sync"]["music_time"]): s for s in self.d["shots"] if s["sync"] and s["sync"]["music"] in ("climax", "drop")}
        for t in (16, 36):
            s = got[t]
            y = s["sync"]
            self.assertAlmostEqual(s["start"] + y["clip_time"] - s["clip_in"], y["at"], 2)
            self.assertAlmostEqual(6 + y["at"], t, delta=0.05)
            self.assertGreater(y["at"] - s["start"], 1)
            self.assertGreater(s["end"] - y["at"], 1.5)  # starts early, and stays after

    def test_pace_follows_energy(self):
        L = lambda a, b: np.mean([s["end"] - s["start"] for s in self.d["shots"] if a <= (s["start"] + s["end"]) / 2 < b])
        self.assertGreater(L(0, 8), L(11, 22))
        x = [round(s["end"] - s["start"], 1) for s in self.d["shots"]]
        self.assertGreater(len(set(x)), 3)

    def test_every_style_shape_and_length(self):
        for n, (st, d) in enumerate([(s, 20) for s in sequence.STYLES] + [("high_energy", 4), ("cinematic_travel", 50)]):
            with self.subTest(st, seconds=d):
                self.sound(
                    sequence.make(
                        dict(
                            project=f"S{n}",
                            music=self.song,
                            place="Nowhere",
                            duration=d,
                            music_start=0,
                            style=st,
                            aspect=("9:16", "16:9", "1:1")[n % 3],
                        ),
                        worker,
                    )
                )

    def test_songs_without_a_beat(self):
        k = np.arange(SR * 25) / SR
        f = save("drone", sum(np.sin(2 * np.pi * q * k + np.sin(0.3 * k)) for q in (110, 165)) * 0.2 * (1 + 0.5 * np.sin(k)))
        self.sound(sequence.make(dict(project="Drone", music=f, place="Nowhere", duration=20), worker))
        self.sound(sequence.make(dict(project="Quiet", music=save("nothing", z(15)), place="Nowhere", duration=12), worker))

    def test_photos_never_get_in(self):
        p = c.execute("SELECT s.id FROM segments s JOIN assets a ON a.id=s.asset_id WHERE a.kind='photo'").fetchone()[0]
        d = sequence.make(
            dict(
                project="NoPhotos",
                music=self.song,
                duration=15,
                music_start=0,
                query="beautiful photo",
                wishes=[dict(where="opening", ids=[p])],
            ),
            worker,
        )
        self.sound(d)
        self.assertNotIn(p, [s["id"] for s in d["shots"]])
        r = resolve.gather("Pictures", [dict(id=p)], worker)
        self.assertEqual(r["clips"], [])
        self.assertIn("photo", r["problems"][0]["error"])
        self.assertEqual(len(resolve.gather("Pictures", [dict(id=p)], worker, photos=True)["clips"]), 1)
        bad = [dict(d["shots"][0], id=p), *d["shots"][1:]]
        self.assertFalse(sequence.check(d["settings"], sequence.song(d), bad)["ok"])  # and a photo slipped in by hand is stopped
        for b in search.story([dict(query="beautiful photo test view")])["beats"]:
            self.assertNotIn(p, [x["id"] for x in b["candidates"]])

    def test_exact_opening_cuts_and_mute(self):
        t = [0.5, 0.95, 1.4, 1.8]
        q = dict(project="Notes", music=self.song, place="Nowhere", duration=30, music_start=6.3)
        d = sequence.make(dict(q, cut_times=t), worker)
        self.assertTrue(d["check"]["ok"], d["check"])
        self.assertEqual([s["start"] for s in d["shots"]][:5], [0, *t])
        self.assertEqual({s["audio"]["db"] for s in d["shots"]}, {-60})
        self.assertFalse(any(s["audio"].get("duck") for s in d["shots"]))
        e = sequence.revise("Notes", worker, replace=[2])
        self.assertEqual([s["start"] for s in e["shots"]], [s["start"] for s in d["shots"]])
        self.assertNotEqual(e["shots"][1]["id"], d["shots"][1]["id"])
        with self.assertRaises(ValueError):
            sequence.make(dict(q, cut_times=[0.1]), worker)

    def test_shortage_is_said(self):
        d = sequence.make(dict(project="Few", music=self.song, duration=45, music_start=0, place="Oldtown"), worker)
        t = self.sound(d)
        self.assertLess(t, 45)
        self.assertTrue(any("Not enough" in n for n in d["notes"]), d["notes"])

    def test_a_change_never_shortens_the_video(self):
        a = sequence.make(dict(project="Tight", music=self.song, duration=12, music_start=0, place="Oldtown"), worker)
        with self.assertRaisesRegex(ValueError, "nothing was changed"):
            sequence.revise("Tight", worker, replace=[1])
        self.assertEqual(sequence.load("Tight")["version"], a["version"])

    def test_changes_touch_only_what_is_named(self):
        key = lambda s: (s["id"], s["start"], s["end"], s["clip_in"])
        a = sequence.make(dict(project="Edit", music=self.song, place="Nowhere", duration=30, music_start=6), worker)
        n = 3
        b = sequence.revise("Edit", worker, lock=[1], replace=[n])
        self.sound(b)
        self.assertEqual(b["version"], 2)
        old = a["shots"][n - 1]
        keep = {key(s) for s in a["shots"]} - {key(old)}
        self.assertTrue(keep <= {key(s) for s in b["shots"]})
        self.assertNotIn(old["id"], [s["id"] for s in b["shots"]])
        self.assertTrue(b["shots"][0]["locked"])
        d = sequence.revise("Edit", worker, redo={"from": 15, "to": 30, "energy": "more"})
        self.sound(d)
        early = lambda q: [key(s) for s in q["shots"] if s["end"] <= 15]
        self.assertEqual(early(b), early(d))
        late = lambda q: sum(s["end"] > 15.05 for s in q["shots"])
        self.assertGreaterEqual(late(d), late(b))
        e = sequence.revise("Edit", worker, redo={"from": 0, "to": 30})
        self.assertEqual(key(e["shots"][0]), key(a["shots"][0]))  # locked, so it stays
        sequence.revise("Edit", worker, unlock=[1])
        f = sequence.revise("Edit", worker, exclude_places=["Oldtown"]) if any(s["place"].startswith("Oldtown") for s in e["shots"]) else e
        sequence.revise("Edit", worker, lock=[1])
        self.assertFalse([s for s in f["shots"] if s["place"].startswith("Oldtown")])
        with self.assertRaises(ValueError):
            sequence.revise("Edit", worker, replace=[1])
        self.assertEqual([key(s) for s in sequence.load("Edit", 1)["shots"]], [key(s) for s in a["shots"]])
        used = {s["id"] for s in sequence.load("Edit")["shots"]}
        o = sequence.replacements("Edit", 2)["options"]
        self.assertTrue(o)
        self.assertFalse(used & {x["id"] for x in o})


class Exports(unittest.TestCase):
    @classmethod
    def setUpClass(k):
        k.song = save("main", song())

    def test_timeline_for_resolve(self):
        f = str(WORK / "main.mp3")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", self.song, f], check=True)
        d = sequence.make(dict(project="Export", music=f, place="Nowhere", duration=40, music_start=6.3), worker)
        r = resolve.export_sequence("Export", worker)
        self.assertTrue(r["proof"]["ok"], r)
        self.assertLess(r["proof"]["largest_error_frames"], 1.001)
        t = E.parse(r["timeline"]).getroot()
        g = lambda x, k: int(x.find(k).text)
        v = t.findall(".//video/track/clipitem")
        a = t.findall(".//audio/track")
        self.assertEqual((len(v), len(a), len(a[0].findall("clipitem")), len(a[1].findall("clipitem"))), (len(d["shots"]), 2, len(v), 1))
        for x, y in zip(v, a[0].findall("clipitem")):
            self.assertEqual([g(x, k) for k in ("start", "end", "in", "out")], [g(y, k) for k in ("start", "end", "in", "out")])
        m = a[1].find("clipitem")
        self.assertEqual(g(m, "end"), g(v[-1], "end"))
        self.assertEqual(t.find(".//samplecharacteristics/height").text, "1920")
        self.assertGreater(len(t.findall(".//sequence/marker")), 4)
        k = [(int(q.find("when").text), float(q.find("value").text)) for q in m.iter("keyframe")]
        self.assertGreater(k[-1][1], 0)
        self.assertEqual([v for _, v in k], sorted((v for _, v in k), reverse=True))
        self.assertAlmostEqual(
            (k[-1][0] - k[0][0]) / r["proof"]["fps"], 1, delta=0.1
        )  # a real one-second fade: a zero would drop off a cliff in Resolve
        edl = Path(r["markers"]).read_text()
        self.assertIn("Climax", edl)
        self.assertIn("ResolveColorRed", edl)
        before = Path(r["timeline"]).read_bytes()
        files = sorted(p.name for p in (Path(r["folder"]) / "Media").iterdir())
        sequence.revise("Export", worker, replace=[2])
        q = resolve.export_sequence("Export", worker)
        self.assertNotEqual(q["timeline"], r["timeline"])
        self.assertEqual(Path(r["timeline"]).read_bytes(), before)
        now = sorted(p.name for p in (Path(r["folder"]) / "Media").iterdir())
        self.assertLessEqual(len(now), len(files) + 1)
        self.assertTrue(set(files) <= set(now))

    def test_other_projects_are_safe(self):
        i = c.execute("SELECT s.id FROM segments s JOIN assets a ON a.id=s.asset_id WHERE filename='clip00.mov'").fetchone()[0]
        resolve.gather("Old Film", [dict(id=i)], worker)
        home = resolve.folder("Old Film")
        was = {p: p.read_bytes() for p in home.rglob("*") if p.is_file()}
        sequence.make(dict(project="Old Film", music=self.song, place="Nowhere", duration=10, music_start=0), worker)
        with self.assertRaises(ValueError):
            resolve.export_sequence("Old Film", worker)
        self.assertEqual({p: p.read_bytes() for p in home.rglob("*") if p.is_file()}, was)

    def test_music_steps_back_under_talking(self):
        f = str(WORK / "media" / "clip01.mov")
        resolve.folder("Dip").mkdir(parents=True, exist_ok=True)
        clips = [dict(id=i, file=f, kind="video", start=1, end=5, at=i * 4, to=i * 4 + 4, db=-24, description="x") for i in range(5)]
        t = resolve.timeline(
            "Dip", dict(name="Dip", clips=clips), song=dict(file=self.song, start=6.3, fade=1, ducks=[(4, 8, -10), (8, 12, -5)])
        )
        x = E.parse(t["file"]).getroot().findall(".//audio/track")[1].find("clipitem")
        a = int(x.find("in").text)
        k = [((int(q.find("when").text) - a) / t["fps"], 20 * np.log10(float(q.find("value").text))) for q in x.iter("keyframe")]
        at = lambda s: float(np.interp(s, *zip(*k)))
        for sec, db in ((0, 0), (3.6, 0), (4.1, -10), (7.9, -10), (11.9, -10), (12.4, 0), (18.9, 0)):
            self.assertAlmostEqual(at(sec), db, delta=0.7, msg=str(sec))
        self.assertLess(at(19.95), -30)
        self.assertEqual([q for q, _ in k], sorted({q for q, _ in k}))

    def test_slow_motion(self):
        """A slowed clip keeps its place, shows the right part, and has no sound."""
        f = str(WORK / "media" / "clip01.mov")
        resolve.folder("Slow").mkdir(parents=True, exist_ok=True)
        clips = [
            dict(id=0, file=f, kind="video", start=1, end=3, at=0, to=2, db=-60, description="x"),
            dict(id=1, file=f, kind="video", start=2, end=3, at=2, to=4, speed=0.5, db=-60, description="x"),
        ]
        t = resolve.timeline("Slow", dict(name="Slow", clips=clips), song=dict(file=self.song, start=0))
        r = E.parse(t["file"]).getroot()
        v = r.findall(".//video/track/clipitem")
        g = lambda k: int(v[1].find(k).text)
        self.assertEqual((g("start"), g("end")), (round(2 * t["fps"]), round(4 * t["fps"])))
        self.assertAlmostEqual(g("in") * 0.5 / t["fps"], 2, delta=0.04)
        self.assertAlmostEqual(g("out") * 0.5 / t["fps"], 3, delta=0.04)
        self.assertLessEqual(g("out"), g("duration"))
        self.assertEqual([p.find("value").text for p in v[1].iter("parameter") if p.find("parameterid").text == "speed"], ["50.0"])
        self.assertEqual(len(r.findall(".//audio/track")[0].findall("clipitem")), 1)
        self.assertIsNone(v[0].find("filter"))

    def test_framing(self):
        """A centred spot really lands in the middle, and no black edge can show."""
        z, a, p = resolve.framing(dict(zoom=1.2, path=[[0, 0.55, 0.5], [1, 0.9, 0.5]]), 1080, 1920)
        self.assertAlmostEqual(p[0][1], -0.06, places=4)
        self.assertAlmostEqual(p[1][1], -0.1, delta=0.011)
        self.assertGreaterEqual(p[1][1], -0.1001)
        self.assertAlmostEqual(resolve.framing(dict(zoom=1.047, turn=1.5, path=[[0, 0.9, 0.1]]), 1080, 1920)[2][0][1], 0, delta=0.02)
        f = str(WORK / "media" / "clip01.mov")
        resolve.folder("Framed").mkdir(parents=True, exist_ok=True)
        clips = [
            dict(
                id=0,
                file=f,
                kind="video",
                start=1,
                end=2,
                at=0,
                to=2,
                speed=0.5,
                frame=dict(zoom=1.2, turn=1, path=[[1, 0.5, 0.5], [2, 0.55, 0.5]]),
                db=-60,
                description="x",
            )
        ]
        t = resolve.timeline("Framed", dict(name="Framed", clips=clips), song=dict(file=self.song, start=0))
        v = E.parse(t["file"]).getroot().find(".//video/track/clipitem")
        g = {p.find("parameterid").text: p for p in v.iter("parameter")}
        self.assertEqual(g["scale"].find("value").text, "120.0")
        self.assertEqual([int(k.find("when").text) for k in g["center"].findall("keyframe")], [round(2 * t["fps"]), round(4 * t["fps"])])
        self.assertIn("speed", g)

    def test_fade_to_black(self):
        f = str(WORK / "media" / "clip01.mov")
        resolve.folder("Fade").mkdir(parents=True, exist_ok=True)
        clips = [dict(id=i, file=f, kind="video", start=1, end=4, at=i * 3, to=i * 3 + 3, db=-60, description="x") for i in range(2)]
        t = resolve.timeline("Fade", dict(name="Fade", clips=clips, fade_out=2), song=dict(file=self.song, start=0, fade=2))
        v = E.parse(t["file"]).getroot().findall(".//video/track/clipitem")
        a = int(v[1].find("in").text)
        k = [(int(q.find("when").text) - a, float(q.find("value").text)) for q in v[1].iter("keyframe")]
        n = int(v[1].find("end").text) - int(v[1].find("start").text)
        self.assertEqual([x for _, x in k], [100, 0])
        self.assertEqual(k[-1][0], n - 1)
        self.assertAlmostEqual((k[1][0] - k[0][0]) / t["fps"], 2, delta=0.05)
        self.assertIsNone(v[0].find("filter"))

    def test_long_songs_do_not_drift(self):
        """Ten minutes at the awkward frame rates: the last cut is as exact as the first."""

        files = [str(WORK / "media" / f"clip{i:02}.mov") for i in (1, 4)]
        for path in files:
            (resolve.folder("Long")).mkdir(parents=True, exist_ok=True)
            g = 2.3713
            n = 250
            t = resolve.timeline(
                "Long",
                dict(
                    name="Long",
                    clips=[
                        dict(
                            id=i,
                            file=path,
                            kind="video",
                            start=1,
                            end=1 + g,
                            at=i * g,
                            to=(i + 1) * g,
                            db=-24,
                            description="x",
                            sync=dict(clip_time=2.0, at=i * g + 1, music_time=7.123 + i * g + 1),
                        )
                        for i in range(n)
                    ],
                ),
                "Timeline.xml",
                dict(file=self.song, start=7.123, fade=0),
                [],
                (1080, 1920),
            )
            off = [abs((p["moment"] + t["origin"]) / t["fps"] - (7.123 + i * g + 1)) * t["fps"] for i, p in enumerate(t["placed"])]
            self.assertLess(max(off), 1.001)
            self.assertLess(abs(np.mean(off[-50:]) - np.mean(off[:50])), 0.2)
            self.assertTrue(all(p["end"] == q["start"] for p, q in zip(t["placed"], t["placed"][1:])))


if __name__ == "__main__":
    unittest.main()
