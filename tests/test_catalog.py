"""Search, assistants, the local service and discovery, checked against the computer-drawn demo catalog. No AI model is needed."""

import http.client
import json
import os
import shutil
import socket
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree as E

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / "engine"
WORK = Path(tempfile.mkdtemp(prefix="fieldnotes-test-"))
sys.path[:0] = [str(ENGINE), str(ROOT / "scripts")]
import demo_catalog

c = demo_catalog.build(WORK / "data")
import ai
import core
import mcp_server
import moments
import pipeline
import places
import resolve
import search


def tearDownModule():
    search.embed_query.close()
    shutil.rmtree(WORK)


def texts(r):
    return [x["description"] for x in r["results"]]


class Searching(unittest.TestCase):
    def test_words_rank_the_right_clip_first(self):
        self.assertIn("night", texts(search.search("town at night", limit=1))[0])
        self.assertIn("Rain", texts(search.search("rain on a lake", limit=1))[0])

    def test_plain_language_becomes_filters(self):
        got = search.search("calm video in Port Ellery at night without people")["understood"]
        self.assertEqual((got["place"], got["daytime"], got["people"], got["kind"]), ("Port Ellery", "night", False, "video"))

    def test_filters_are_strict(self):
        for x in search.search("", place="Harrow Pass", limit=60)["results"]:
            self.assertIn("Harrow Pass", x["place"])
        self.assertEqual(search.search("", date_from="2025-06-03", date_to="2025-06-03", limit=60)["matches"], 4)
        self.assertFalse([t for t in texts(search.search("lake", exclude=["rain"], limit=60)) if "Rain" in t])

    def test_unknown_filter_is_refused(self):
        with self.assertRaisesRegex(ValueError, "Unknown filter: colour"):
            search.search("sea", colour="red")

    def test_hostile_text_is_only_text(self):
        for q in ('" OR 1=1 --', "'; DROP TABLE assets;", "NEAR(", "*", '"""', "a" * 5000):
            search.search(q)
        self.assertEqual(c.execute("SELECT count(*) FROM assets").fetchone()[0], 12)

    def test_speech_and_sound(self):
        self.assertEqual(search.speech("harbour opens")["results"][0]["text"], "The harbour opens at ten")
        self.assertEqual(len(search.search_sound("rain", clean=True)["results"]), 2)

    def test_story_never_repeats_a_clip(self):
        beats = [dict(query="mountain", seconds=3), dict(query="mountain", seconds=2), dict(query="night town", role="closing")]
        first = [b["candidates"][0]["id"] for b in search.story(beats, per_beat=2)["beats"]]
        self.assertEqual(len(set(first)), 3)

    def test_outings_are_split_by_time_and_distance(self):
        self.assertGreaterEqual(c.execute("SELECT count(*) FROM events").fetchone()[0], 3)


class Judging(unittest.TestCase):
    """Speech models invent lines over noise. A line is judged by evidence, not by its wording alone."""

    def say(self, text, vad, conf, end=2.0, lang=0.99):
        line = dict(start=0, end=end, text=text, conf=conf, vad=vad)
        return ai.judge(line, 6, dict(lang_p=lang), 0.9, [])["status"]

    def test_subtitle_credits(self):
        self.assertEqual(self.say("Thank you for watching!", 0.97, 0.92), "ok")  # really spoken
        self.assertEqual(self.say("Thank you for watching!", 0.4, 0.92), "unlikely")

    def test_weak_evidence(self):
        self.assertEqual(self.say("We are almost at the waterfall", 0.95, 0.9), "ok")
        self.assertEqual(self.say("We are almost at the waterfall", 0.3, 0.9), "check")
        self.assertEqual(self.say("We are almost there", 0.95, 0.9, lang=0.3), "check")

    def test_measured_direction_beats_the_model(self):
        t = "The camera pans right from a gate to a valley."
        self.assertEqual(moments.direction(t, "pan left"), "The camera pans left from a gate to a valley.")
        self.assertEqual(moments.direction(t, "handheld"), "The camera pans from a gate to a valley.")


class Places(unittest.TestCase):
    def test_own_towns_can_be_added(self):
        f = core.DATA / "places.csv"
        shutil.copy(ROOT / "config/places.example.csv", f)
        self.addCleanup(f.unlink)
        cities = places.load_cities()
        self.assertEqual(places.city(48.8606, 2.3376, cities), "Paris")

    def test_sun_height(self):
        self.assertGreater(places.sun(1750507200, 23.4, 0), 85)  # June solstice, noon, on the tropic
        self.assertLess(places.sun(1750464000, 23.4, 0), -35)


class Assistants(unittest.TestCase):
    def go(self, name, **a):
        r = mcp_server.handle(dict(method="tools/call", params=dict(name=name, arguments=a)))
        return r.get("isError", False), r["content"][0]["text"]

    def test_pages_do_not_overlap(self):
        a = json.loads(self.go("search_footage", query="hills", limit=2)[1])
        b = json.loads(self.go("search_footage", query="hills", limit=2, offset=a["next_offset"])[1])
        self.assertFalse({x["id"] for x in a["results"]} & {x["id"] for x in b["results"]})

    def test_errors_are_answers_not_crashes(self):
        self.assertEqual(self.go("search_footage", query="sea", colour="red"), (True, "Unknown filter: colour"))
        self.assertTrue(self.go("get_clip", id=10**9)[0])
        self.assertTrue(self.go("no_such_tool")[0])

    def test_protocol_over_a_pipe(self):
        ask = [
            dict(id=1, method="initialize", params=dict(protocolVersion="2025-06-18")),
            dict(method="notifications/initialized"),
            dict(id=2, method="tools/list"),
            dict(id=3, method="tools/call", params=dict(name="get_clip", arguments=dict(id=1, preview=True))),
            dict(id=4, method="nope"),
        ]
        lines = "".join(json.dumps(dict(jsonrpc="2.0", **a)) + "\n" for a in ask)
        p = subprocess.run([sys.executable, "-B", ENGINE / "mcp_server.py"], input=lines, capture_output=True, text=True, timeout=40)
        r = {x["id"]: x for x in map(json.loads, p.stdout.splitlines())}
        self.assertEqual(sorted(r), [1, 2, 3, 4])
        self.assertEqual(len(r[2]["result"]["tools"]), 20)
        self.assertEqual(r[3]["result"]["content"][1]["type"], "image")
        self.assertEqual(r[4]["error"]["code"], -32601)

    @unittest.skipUnless(sys.platform == "darwin", "uses the macOS sandbox")
    def test_searching_works_where_writing_is_forbidden(self):
        d = WORK / "locked"
        d.mkdir()
        c.commit()
        sqlite3.connect(core.DB).execute("VACUUM INTO ?", (str(d / "catalog.sqlite"),))
        rules = WORK / "rules.sb"
        rules.write_text(f'(version 1)(allow default)(deny file-write* (subpath "{d.resolve()}"))')
        ask = (
            json.dumps(dict(id=1, method="tools/call", params=dict(name="search_footage", arguments=dict(query="mountain", limit=2))))
            + "\n"
        )
        cmd = ["/usr/bin/sandbox-exec", "-f", str(rules), sys.executable, "-B", str(ENGINE / "mcp_server.py")]
        r = subprocess.run(cmd, input=ask, capture_output=True, text=True, timeout=60, env=dict(os.environ, FIELDNOTES_DATA=str(d)))
        self.assertEqual(len(json.loads(json.loads(r.stdout)["result"]["content"][0]["text"])["results"]), 2)
        self.assertEqual([p.name for p in d.iterdir()], ["catalog.sqlite"])


class Doors(unittest.TestCase):
    """The local service answers only this Mac, and only with the private key."""

    @classmethod
    def setUpClass(cls):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            cls.port = s.getsockname()[1]
        env = dict(os.environ, FIELDNOTES_PORT=str(cls.port))
        cls.p = subprocess.Popen([sys.executable, "-B", str(ENGINE / "server.py")], env=env, stdout=subprocess.PIPE, text=True)
        cls.p.stdout.readline()

    @classmethod
    def tearDownClass(cls):
        cls.p.terminate()
        cls.p.wait(30)
        cls.p.stdout.close()

    def ask(self, method, path, body=None, key=None, host=None):
        h = {"Authorization": "Bearer " + (core.TOKEN.read_text() if key is None else key)}
        if host:
            h["Host"] = host
        x = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        x.request(method, path, json.dumps(body) if body is not None else None, h)
        r = x.getresponse()
        d = r.read()
        x.close()
        return r.status, d

    def test_key_host_and_file_mode(self):
        self.assertEqual(self.ask("GET", "/status", key="wrong")[0], 401)
        self.assertEqual(self.ask("GET", "/thumb/1", key="")[0], 401)
        self.assertEqual(self.ask("GET", "/status", host="rebind.example.com")[0], 403)
        self.assertEqual(oct(core.TOKEN.stat().st_mode)[-3:], "600")

    def test_bad_requests(self):
        self.assertEqual(self.ask("POST", "/settings", dict(nope=1))[0], 400)
        self.assertEqual(self.ask("POST", "/sources", dict(path="/"))[0], 400)
        self.assertEqual(self.ask("GET", "/nowhere")[0], 404)

    def test_routes(self):
        self.assertEqual(json.loads(self.ask("GET", "/status")[1])["cataloged"], 12)
        self.assertEqual(len(json.loads(self.ask("GET", "/search?q=green%20hills&limit=2")[1])["results"]), 2)
        self.assertEqual(self.ask("GET", "/thumb/1")[1][:2], b"\xff\xd8")


class Originals(unittest.TestCase):
    def test_project_round_trip(self):
        r = resolve.gather("Test film", [dict(id=1), dict(id=5, start=1, end=3), dict(id=999999)], None)
        self.assertEqual((len(r["clips"]), r["problems"][0]["id"]), (2, 999999))
        t = E.parse(r["timeline"]).getroot()
        ends = [(int(x.find("start").text), int(x.find("end").text)) for x in t.findall(".//video/track/clipitem")]
        self.assertEqual([e[0] for e in ends], [0, ends[0][1]])
        for f in [f for f in t.iter("file") if len(f)]:
            self.assertRegex(f.find("timecode/string").text, r"^\d\d:\d\d:\d\d[:;]\d\d$")  # Resolve refuses files without one
        self.assertEqual(len(resolve.cleanup("Test film")["would_delete"]), 2)
        self.assertTrue(all(Path(x["file"]).exists() for x in r["clips"]))
        edited = Path(r["clips"][1]["file"])
        os.utime(edited, (1, 1))
        done = resolve.cleanup("Test film", confirm=True)
        self.assertEqual((done["deleted"], len(done["kept"])), (1, 1))  # a file somebody changed is never deleted
        self.assertTrue(edited.exists())
        self.assertEqual(len(list((WORK / "data/media").iterdir())), 12)

    def test_drop_frame_timecode(self):
        ask = (("00:01:00;02", 30), ("00:10:00;00", 30), ("01:00:00;00", 60), ("10:20:30:00", 30))
        self.assertEqual([resolve.frames(*q) for q in ask], [1800, 17982, 215784, 1116900])

    def test_project_names_stay_inside(self):
        root = Path(core.settings()["projects_dir"]).resolve()
        for n in ("../../etc", "/tmp/x", "a/../../b"):
            self.assertEqual(resolve.folder(n).resolve().parent, root)
        with self.assertRaises(ValueError):
            resolve.folder("../..")


class Changes(unittest.TestCase):
    def test_new_renamed_copied_edited_removed(self):
        d = WORK / "drive"
        d.mkdir()
        (d / "a.mp4").write_bytes((WORK / "data/media/scene_01.mov").read_bytes() + b"unique")
        sid = c.execute("INSERT INTO sources(kind,name,path) VALUES('folder','drive',?)", (str(d),)).lastrowid
        p = pipeline.Pipeline()

        def scan():
            p.folder(c, c.execute("SELECT * FROM sources WHERE id=?", (sid,)).fetchone())
            return [tuple(r) for r in c.execute("SELECT ref,missing,native_v FROM assets WHERE source_id=? ORDER BY id", (sid,))]

        self.assertEqual(scan(), [("a.mp4", 0, 0)])
        c.execute("UPDATE assets SET native_v=1 WHERE source_id=?", (sid,))
        self.assertEqual(scan(), [("a.mp4", 0, 1)])
        (d / "a.mp4").rename(d / "b.mp4")
        self.assertEqual(scan(), [("b.mp4", 0, 1)])  # a new name is not new footage
        shutil.copy2(d / "b.mp4", d / "copy.mp4")
        self.assertEqual(len(scan()), 1)
        (d / "copy.mp4").unlink()
        with open(d / "b.mp4", "ab") as f:
            f.write(b"edit")
        self.assertEqual(scan(), [("b.mp4", 0, 0)])  # changed footage is read again
        (d / "b.mp4").unlink()
        self.assertEqual(scan()[0][1], 1)
        c.execute("DELETE FROM assets WHERE source_id=?", (sid,))
        c.execute("DELETE FROM sources WHERE id=?", (sid,))
        c.commit()

    def test_backup_and_export(self):
        self.assertEqual(sqlite3.connect(core.backup()).execute("SELECT count(*) FROM assets").fetchone()[0], 12)
        rows = [json.loads(x) for x in Path(core.export()).read_text().splitlines()]
        self.assertTrue(any(r["transcript"] for r in rows))
        self.assertNotIn("thumb", rows[0]["segments"][0])


if __name__ == "__main__":
    unittest.main()
