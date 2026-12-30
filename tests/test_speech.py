"""Is anyone talking, and is a written line believable? Uses made-up sound and made-up lines only."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = tempfile.TemporaryDirectory(prefix="fieldnotes-speech-")
os.environ.setdefault("FIELDNOTES_DATA", WORK.name)
sys.path.insert(0, str(ROOT / "engine"))
import ai
import core
import numpy as np
import vad

WEIGHTS = ROOT / "assets/vad.npz"


def line(text="The harbour opens at ten", **k):
    return dict(dict(text=text, start=0.0, end=2.0, vad=0.95, conf=0.93), **k)


def judge(l, tokens=7, apple=0.9, before=(), **clip):
    return ai.judge(l, tokens, dict(dict(lang_p=0.97), **clip), apple, before)


class Believable(unittest.TestCase):
    def test_clear_line_is_kept(self):
        l = judge(line())
        self.assertEqual((l["status"], l["why"]), ("ok", ""))

    def test_one_doubt_asks_for_a_check(self):
        l = judge(line(conf=0.4))
        self.assertEqual((l["status"], l["why"]), ("check", "speech model unsure"))

    def test_three_doubts_are_unlikely(self):
        l = judge(line(conf=0.4, vad=0.3), lang_p=0.2)
        self.assertEqual(l["status"], "unlikely")

    def test_a_line_that_repeats_is_not_trusted(self):
        self.assertIn("repeats itself", judge(line("go go go go go go go go"))["why"])
        self.assertIn("repeats itself", judge(line(), before=["The harbour opens at ten"])["why"])

    def test_impossible_speed_is_noticed(self):
        self.assertIn("too many words", judge(line(), tokens=60)["why"])
        self.assertIn("too few words", judge(line(end=9.0), tokens=3)["why"])


class Talking(unittest.TestCase):
    def test_short_gaps_join_and_blips_are_dropped(self):
        p = np.zeros(200, "f4")
        p[20:50] = p[60:90] = 0.9  # 0.3 s apart, so one stretch
        p[150:153] = 0.9  # a tenth of a second
        parts = vad.regions(p)
        self.assertEqual(len(parts), 1)
        self.assertLess(parts[0][0], 20 * 0.032)
        self.assertGreater(parts[0][1], 90 * 0.032)

    @unittest.skipUnless(WEIGHTS.exists(), "run scripts/fetch_assets.py first")
    def test_noise_and_silence_are_not_talking(self):
        core.RES, vad._w = WEIGHTS.parent, None
        noise = np.random.default_rng(1).normal(0, 0.03, 16000 * 3).astype("f4")
        for x in (np.zeros(16000 * 3, "f4"), noise):
            self.assertEqual(vad.regions(vad.probabilities(x)), [])

    @unittest.skipUnless(WEIGHTS.exists() and Path("/usr/bin/say").exists(), "needs macOS and scripts/fetch_assets.py")
    def test_a_computer_voice_is_found_where_it_speaks(self):
        core.RES, vad._w = WEIGHTS.parent, None
        wav = Path(WORK.name) / "voice.wav"
        subprocess.run(["say", "-o", wav, "--data-format=LEI16@16000", "The harbour opens at ten, and the first boat leaves at eleven."], check=True)  # fmt: skip
        voice = vad.read(wav)
        if np.abs(voice).max() < 0.01:
            self.skipTest("this Mac has no voice installed")
        parts = vad.regions(vad.probabilities(np.concatenate([np.zeros(32000, "f4"), voice, np.zeros(32000, "f4")])))
        self.assertTrue(parts)
        self.assertGreater(parts[0][0], 1.5)
        self.assertLess(parts[-1][1], 2 + len(voice) / 16000 + 0.5)


if __name__ == "__main__":
    unittest.main()
