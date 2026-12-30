"""Long unattended reads: heat, charger, space, internet, pause and crash. No AI models and no real media are used."""

import os
import shutil
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

WORK = Path(tempfile.mkdtemp(prefix="fieldnotes-guard-"))
os.environ["FIELDNOTES_DATA"] = str(WORK / "data")
sys.path.insert(0, str(Path(__file__).parents[1] / "engine"))
import core
import guard
import pipeline

core.setup()
core.set_setting("limit_dates", False)
core.set_setting("batch", 5)
c = core.db()


def tearDownModule():
    shutil.rmtree(WORK)


class Fake:
    dead = False

    def close(self):
        pass


class Reading(pipeline.Pipeline):
    """The real run loop with a pretend batch that marks videos as read."""

    seen = nap = 0

    def discover(self, *a):
        pass

    def batch(self, c, s, worker, rows):
        for r in rows:
            self.check()
            time.sleep(self.nap)
            self.seen += 1
            c.execute("UPDATE assets SET " + ",".join(f"{k}_v={v}" for k, v in core.VERSIONS.items()) + " WHERE id=?", (r["id"],))
            c.commit()


class Guarding(unittest.TestCase):
    def setUp(self):
        self.now = dict(heat=0, plug=True, free=90.0, net=True)
        c.execute("DELETE FROM assets")
        core.set_setting("only_country", "")
        for i in range(30):
            c.execute(
                "INSERT INTO assets(uid,source_id,ref,kind,country,duration,created) VALUES(?,1,?,'video',?,5,?)",
                (f"x{i}", str(i), "Norway" if i < 20 else "Japan", i),
            )
        c.commit()
        real = guard.Guard
        for p in (
            mock.patch.object(guard, "heat", lambda: self.now["heat"]),
            mock.patch.object(guard, "plugged_in", lambda: self.now["plug"]),
            mock.patch.object(core, "free_gb", lambda: self.now["free"]),
            mock.patch.object(guard, "online", lambda: self.now["net"]),
            mock.patch.object(guard, "Guard", lambda gb: real(gb, every=0.02, calm=0.1)),
            mock.patch.object(pipeline, "Worker", Fake),
            mock.patch.object(pipeline.events, "rebuild", lambda c: None),
        ):
            p.start()
            self.addCleanup(p.stop)

    def until(self, test, why, t=8):
        end = time.time() + t
        while not test():
            self.assertLess(time.time(), end, why)
            time.sleep(0.01)

    def left(self):
        return c.execute("SELECT count(*) FROM assets WHERE embed_v=0").fetchone()[0]

    def test_waits_and_goes_on_alone(self):
        for key, bad, good, words in (("heat", 3, 0, "cool"), ("plug", False, True, "charger"), ("free", 5.0, 90.0, "space")):
            c.execute("UPDATE assets SET embed_v=0")
            c.commit()
            P = Reading()
            P.nap = 0.02
            P.start(discover=False)
            self.until(lambda: P.seen > 3, "start")
            self.now[key] = bad
            self.until(lambda: words in P.message, words)
            n = P.seen
            time.sleep(0.2)
            self.assertEqual(P.seen, n)
            self.assertEqual(P.state, "running")
            self.now[key] = good
            P.thread.join(8)
            self.assertEqual((P.state, self.left()), ("idle", 0))
            self.assertIn(words, P.stats["mac"]["waits"][0]["why"])
        self.assertEqual(c.execute("SELECT sum(attempts) FROM assets").fetchone()[0], 0)

    def test_needs_to_cool_well_below_the_limit(self):
        g = guard.Guard(12)
        self.addCleanup(g.close)
        self.now["heat"] = 3
        self.until(lambda: g.hold, "hold")
        done = []
        stop = threading.Event()
        t = threading.Thread(target=lambda: done.append(g.rest(stop, lambda m: None)))
        t.start()
        self.now["heat"] = 2
        time.sleep(0.3)
        self.assertFalse(done)
        self.now["heat"] = 1
        t.join(3)
        self.assertEqual(done, [True])
        self.assertIsNone(g.hold)

    def test_hot_means_half_speed(self):
        g = guard.Guard(12)
        self.addCleanup(g.close)
        self.now["heat"] = 2
        self.until(lambda: g.slow, "slow")
        self.assertIsNone(g.hold)
        self.now["heat"] = 1
        self.until(lambda: not g.slow, "normal again")

    def test_pause_while_waiting_then_resume(self):
        self.now["plug"] = False
        P = Reading()
        P.start(discover=False)
        self.until(lambda: "charger" in P.message, "wait")
        P.stop("paused")
        P.thread.join(5)
        self.assertEqual(P.state, "paused")
        self.now["plug"] = True
        P.resume()
        P.thread.join(8)
        self.assertEqual((P.state, self.left()), ("idle", 0))

    def test_resume_keeps_to_what_was_asked(self):
        ids = [r[0] for r in c.execute("SELECT id FROM assets WHERE country='Norway' LIMIT 12")]
        P = Reading()
        P.nap = 0.02
        P.start(discover=False, ids=ids)
        self.until(lambda: P.seen > 2, "start")
        P.stop("paused")
        P.thread.join(5)
        P.resume()
        P.thread.join(8)
        self.assertEqual(self.left(), 18)

    def test_one_country_only(self):
        core.set_setting("only_country", "Norway")
        P = Reading()
        P.start(discover=False)
        P.thread.join(8)
        self.assertEqual(self.left(), 10)
        self.assertEqual(c.execute("SELECT count(*) FROM assets WHERE embed_v=0 AND country='Japan'").fetchone()[0], 10)
        self.assertEqual(P.status()["in_scope"], 20)

    def test_no_internet_uses_up_no_tries(self):
        class Lost(Fake):
            def ask(w, **k):
                if not self.now["net"]:
                    raise RuntimeError("offline")
                raise RuntimeError("broken video")

        self.now["net"] = False
        with mock.patch.object(pipeline, "Worker", Lost):
            P = pipeline.Pipeline()
            P.start(discover=False, limit=5)
            self.until(lambda: "internet" in P.message, "wait")
            self.assertEqual(c.execute("SELECT sum(attempts) FROM assets").fetchone()[0], 0)
            self.now["net"] = True
            P.thread.join(8)
            self.assertEqual(c.execute("SELECT sum(attempts) FROM assets").fetchone()[0], 5)

    def test_reader_that_died_is_started_again(self):
        made = []

        class Dies(Fake):
            def __init__(w):
                made.append(w)

        with mock.patch.object(pipeline, "Worker", Dies):
            P = Reading()
            P.nap = 0.02
            P.start(discover=False)
            self.until(lambda: P.seen > 2, "start")
            made[0].dead = True
            P.thread.join(8)
            self.assertEqual((len(made), self.left(), P.state), (2, 0, "idle"))


if __name__ == "__main__":
    unittest.main()
