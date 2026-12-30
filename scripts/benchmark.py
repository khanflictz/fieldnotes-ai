"""Times the parts of Fieldnotes that need no AI model, on made-up data. Takes about a minute and prints a Markdown table.

    python3.12 scripts/benchmark.py [--rows 10000]

It does not measure the vision, speech or embedding models: those depend on your footage and need several GB of weights.
"""

import argparse
import contextlib
import io
import platform
import statistics
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path

import numpy as np

import demo_catalog

ROOT = Path(__file__).resolve().parents[1]
SR, BEAT, ROUNDS = 22050, 0.5, 15


def timed(work, rounds=ROUNDS):
    """Median and slowest of several runs in milliseconds, after one run that is not counted."""
    work()
    took = []
    for _ in range(rounds):
        t = time.perf_counter()
        work()
        took.append((time.perf_counter() - t) * 1000)
    return statistics.median(took), max(took)


def grow(c, rows):
    """Copies the twelve demo clips until there are enough, and gives each a random unit vector in place of a real embedding."""
    a_cols = [r[1] for r in c.execute("PRAGMA table_info(assets)") if r[1] not in ("id", "uid")]
    s_cols = [r[1] for r in c.execute("PRAGMA table_info(segments)") if r[1] not in ("id", "asset_id", "thumb")]
    base = [(r["id"], r["asset_id"]) for r in c.execute("SELECT id, asset_id FROM segments ORDER BY id").fetchall()]
    r = np.random.default_rng(1)
    have = len(base)
    for n in range(have, rows):
        s, a = base[n % have]
        new = c.execute(f"INSERT INTO assets(uid,{','.join(a_cols)}) SELECT ?,{','.join(a_cols)} FROM assets WHERE id=?", (f"copy:{n}", a)).lastrowid  # fmt: skip
        g = c.execute(f"INSERT INTO segments(asset_id,{','.join(s_cols)}) SELECT ?,{','.join(s_cols)} FROM segments WHERE id=?", (new, s)).lastrowid  # fmt: skip
        c.execute("INSERT INTO words(rowid,seen,speech,place,feel) SELECT ?,seen,speech,place,feel FROM words WHERE rowid=?", (g, s))
        v = r.normal(size=768)
        c.execute("INSERT INTO vectors VALUES(?,?,?)", (g, "text", (v / np.linalg.norm(v)).astype("f2").tobytes()))
    c.commit()


def click_song(path, seconds=60):
    """Clicks at an exact 120 beats a minute, so the true time of every beat is known."""
    x = np.random.default_rng(2).normal(0, 0.002, seconds * SR)
    k = np.arange(int(0.12 * SR)) / SR
    for n in range(int(seconds / BEAT)):
        i = round(n * BEAT * SR)
        s = np.sin(2 * np.pi * (60 if n % 4 == 0 else 180) * k) * np.exp(-k / 0.03) * (0.9 if n % 4 == 0 else 0.5)
        x[i : i + len(k)] += s[: len(x) - i]
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(x, -1, 1) * 32000).astype("<i2").tobytes())


def machine():
    if sys.platform != "darwin":
        return platform.processor() or platform.machine()
    ask = lambda k: subprocess.run(["/usr/sbin/sysctl", "-n", k], capture_output=True, text=True).stdout.strip()
    return f"{ask('machdep.cpu.brand_string')}, {int(ask('hw.memsize')) / 2**30:.0f} GB, macOS {platform.mac_ver()[0]}"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rows", type=int, default=10000)
    rows = p.parse_args().rows
    out = []
    with tempfile.TemporaryDirectory(prefix="fieldnotes-bench-") as tmp:
        with contextlib.redirect_stdout(io.StringIO()):
            c = demo_catalog.build(Path(tmp) / "catalog")
        grow(c, rows)
        import core
        import music
        import search
        import vad

        def no_model(_):
            raise RuntimeError("no model in this benchmark")

        search.embed_query = no_model  # search then falls back to words, as it does when the model is missing
        add = lambda what, work: out.append((what, *timed(work)))
        add(f"Filter search (place, time of day), {rows:,} clips", lambda: search.search("", place="Harrow Pass", daytime="day"))
        add(f"Word search, {rows:,} clips, no embedding model", lambda: search.search("sunset over the hills"))
        q = np.random.default_rng(3).normal(size=768).astype("f4")
        search.text_vec.get()
        add(f"Compare one vector with {rows - 12:,} vectors of 768 numbers", lambda: search.text_vec.rank(q))
        song = Path(tmp) / "clicks.wav"
        click_song(song)
        add("Read a 60 s song: beats, bars, sections", lambda: music.read(song))
        beats = np.array(music.read(song)["beats"])
        core.RES = ROOT / "assets"
        if (core.RES / "vad.npz").exists():
            sound = np.random.default_rng(4).normal(0, 0.05, 30 * 16000).astype("f4")
            add("Speech detector on 30 s of sound", lambda: vad.probabilities(sound))
    print(f"{machine()}, Python {platform.python_version()}, NumPy {np.__version__}, {time.strftime('%Y-%m-%d')}\n")
    print(f"| Work | Median of {ROUNDS} | Slowest |\n|---|---:|---:|")
    for what, mid, top in out:
        print(f"| {what} | {mid:,.1f} ms | {top:,.1f} ms |")
    if len(beats):
        off = np.abs(beats - np.round(beats / BEAT) * BEAT) * 1000
        print(f"\nBeat times on the click track: {len(beats)} found, median error {np.median(off):.1f} ms, largest {off.max():.1f} ms.")
    else:
        print("\nNo steady beat was found on the click track.")


if __name__ == "__main__":
    main()
