"""The finishing tool's decisions, with made-up pictures. Resolve itself is checked by hand, see docs/RESOLVE.md."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).parents[1] / "resolve"))
import finish

np = finish.np
DAY, NIGHT, SUNSET = (
    ["day", "bright", "city", "outdoor", ""],
    ["night", "neon", "city", "outdoor", ""],
    ["sunrise_or_sunset", "golden", "beach", "outdoor", ""],
)


def m(ev=0, cast=None, **k):
    return dict(dict(ev=ev, cast=cast, white=0, top=0.8, black=0, sat=0.3, green=0), **k)


class Deciding(unittest.TestCase):
    def test_good_shots_are_left_alone(self):
        self.assertLess(abs(finish.decide(m(0), DAY, 0)[0]), 0.01)

    def test_dark_day_is_lifted_and_bright_day_is_lowered(self):
        self.assertGreater(finish.decide(m(-2), DAY, 0)[0], 0.3)
        self.assertLess(finish.decide(m(1.4), DAY, 0)[0], -0.3)

    def test_night_stays_night(self):
        self.assertLessEqual(finish.decide(m(-4.5), NIGHT, 0)[0], 0.2)

    def test_sunset_keeps_its_warmth(self):
        self.assertFalse(finish.decide(m(-1, [0.5, 0, -0.5]), SUNSET, 0)[1].any())

    def test_white_balance_is_gentle(self):
        w = finish.decide(m(0, [1, 0, -1]), DAY, 0)[1]
        self.assertTrue(-0.11 < w[0] < 0 < w[2] < 0.11)

    def test_a_bright_sky_is_not_pushed(self):
        self.assertLess(finish.decide(m(-2, top=0.99), DAY, 0)[0], finish.decide(m(-2), DAY, 0)[0])

    def test_blue_sky_is_not_called_a_cast(self):
        x = np.tile([0.45, 0.62, 0.9], (9216, 1))
        with mock.patch.object(finish, "read", lambda f: x):
            self.assertIsNone(finish.look_at(["a"])["cast"])

    def test_hdr_and_plain_clips(self):
        self.assertEqual(finish.base("Rec.2100 HLG", True), (-0.6, 1.15))
        self.assertEqual(finish.base("Project", False), (0, 1))
        self.assertGreater(finish.base("Project", True)[1], 1)


class Colour(unittest.TestCase):
    def test_pale_shots_get_more_and_people_less(self):
        rich = finish.LOOKS["rich"]
        f = lambda sat, people=False, own=(1, 0): finish.richness(rich, dict(sat=sat, green=0), people, own)
        self.assertGreater(f(0.1), f(0.3))
        self.assertGreater(f(0.3), f(0.6))
        self.assertGreater(f(0.6), 1)
        self.assertLess(f(0.2, True), f(0.2))
        self.assertAlmostEqual(f(0.3, own=(1.2, 0)), f(0.3) * 1.2)
        self.assertAlmostEqual(finish.richness(finish.LOOKS["nostalgic"], dict(sat=0.1, green=0), False), 0.93)


class Sky(unittest.TestCase):
    def di(self, *rgb):
        import numpy as np

        v = (np.array(rgb) / 255) ** 2.4 @ np.linalg.inv(finish.TO_709).T
        return (np.log2(v + 0.0075) + 7) * finish.STOP

    def test_only_sky_blue_changes(self):
        import numpy as np

        out = finish.sky_blue(np.array([self.di(187, 197, 213)]), 1)[0]
        was = self.di(187, 197, 213)
        self.assertGreater(out[2] - out[0], 1.4 * (was[2] - was[0]))
        for c in ((187, 161, 183), (229, 229, 230), (208, 199, 187), (98, 114, 88), (200, 150, 120), (40, 52, 59)):
            self.assertTrue(np.allclose(finish.sky_blue(np.array([self.di(*c)]), 1)[0], self.di(*c)), c)
        self.assertTrue(np.allclose(finish.sky_blue(np.array([was]), 0)[0], was))

    def test_table(self):
        import tempfile

        with tempfile.TemporaryDirectory() as t:
            f = Path(t) / finish.sky_table(0.5, t)
            l = f.read_text().splitlines()
            self.assertEqual(len(l), 2 + 33**3)
            self.assertEqual(f.name, "Sky 050.cube")


class Writing(unittest.TestCase):
    def test_next_version_goes_into_the_open_project(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t) / ".resolve"
            home = Path(t) / "Trip"
            home.mkdir()
            (home / "Timeline v4.xml").write_text(
                "<pathurl>file://localhost/a/My%20clip.MOV</pathurl><pathurl>file://localhost/a/B%26C.MOV</pathurl><pathurl>file://localhost/a/My%20clip.MOV</pathurl>"
            )
            (home / "Timeline v4 plan.json").write_text(
                json.dumps(dict(project="Trip", version=4, shape="9:16", export=dict(fps=29.97), shots=[dict(n=1, id=-1)]))
            )
            with mock.patch.object(finish, "PROJECTS", Path(t)), mock.patch.object(finish, "ROOT", root), mock.patch("builtins.print"):
                finish.prepare(type("A", (), dict(project="Trip", version=4, look="rich", name="Trip V11", into="Trip v10")))
            job = (root / "job.txt").read_text()
            self.assertIn("project\tTrip v10\ntimeline\tTrip V11\n", job)
            self.assertIn("into\tTrip v10\n", job)
            self.assertIn("media\t/a/My clip.MOV\nmedia\t/a/B&C.MOV\n", job)
            self.assertNotIn("video\t", job)

    def test_job_and_three_rounds(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t) / ".resolve"
            home = Path(t) / "Trip"
            home.mkdir()
            (home / "Timeline v3 plan.json").write_text(
                json.dumps(
                    dict(
                        project="Trip",
                        version=3,
                        shape="16:9",
                        export=dict(fps=29.97),
                        title=dict(
                            text="TRIP",
                            until=2,
                            height=0.67,
                            fonts=[dict(at=0, font="Didot", style="Bold", size=0.2), dict(at=1, font="Impact", style="Regular")],
                        ),
                        shots=[dict(n=1, id=-1), dict(n=2, id=-2, speed=0.5)],
                        markers=[dict(at=2, kind="Climax", name="Big\tone", note="x\ny")],
                    )
                )
            )
            with (
                mock.patch.object(finish, "PROJECTS", Path(t)),
                mock.patch.object(finish, "ROOT", root),
                mock.patch("builtins.print") as out,
            ):
                finish.prepare(type("A", (), dict(project="Trip", version=None, look="natural", name=None)))
                job = (root / "job.txt").read_text()
                self.assertIn("width\t1920", job)
                self.assertIn("marker\t60\tRed\tBig one\tx y", job)
                self.assertIn("project\tTrip finished", job)
                self.assertIn("slow\t2\n", job)
                self.assertIn("title\tTRIP\t60\t0.67\nfont\t0\tDidot\tBold\t0.2\nfont\t30\tImpact\tRegular\t0.3\n", job)
                self.assertNotIn("video\t", job)
                (root / "job.txt").rename(root / "job.done.txt")
                (root / "spaces.txt").write_text("Rec.2100 HLG\nProject\n")
                with mock.patch.object(finish, "look_at", lambda f: m(-1.8)):
                    [finish.measure(n) for n in range(4)]
            lines = [c.args[0] for c in out.call_args_list if c.args]
            cdl = [l.split("\t") for l in lines if l.startswith("cdl")]
            self.assertEqual(len(cdl), 8)
            self.assertEqual({x[2] for x in cdl}, {"1", "2"})
            self.assertEqual(lines.count("end"), 4)
            for x in cdl:
                self.assertTrue(all(0.85 <= float(v) <= 1.3 for v in x[3].split()))
                self.assertTrue(all(abs(float(v)) < 0.2 for v in x[4].split()))
                self.assertTrue(0.9 <= float(x[6]) <= 1.1)


if __name__ == "__main__":
    unittest.main()
