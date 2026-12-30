"""Reads one song on this Mac: beats, bars, sections, builds, peaks, pauses. Only NumPy and FFmpeg, nothing is sent anywhere."""

import hashlib
import json
import subprocess
import time
from pathlib import Path
import numpy as np
import core

VERSION = 1  # raise it to have every song read again
SR, HOP, WIN = 22050, 256, 2048
RATE = SR / HOP  # measurements per second, about 86
KEYS = "C C# D D# E F F# G G# A A# B".split()
MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def tool(name):
    return next((x for x in (f"/opt/homebrew/bin/{name}", f"/usr/local/bin/{name}") if Path(x).exists()), name)


def decode(path):
    r = subprocess.run(
        [tool("ffmpeg"), "-v", "error", "-nostdin", "-i", str(path), "-map", "0:a:0", "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
        capture_output=True,
    )
    x = np.frombuffer(r.stdout, "<f4")
    if len(x) < SR:
        raise ValueError("This file has no sound Fieldnotes can read, or it is shorter than one second")
    return np.nan_to_num(x)


def smooth(v, seconds, rate=RATE):
    n = max(1, int(seconds * rate)) | 1
    if n == 1 or len(v) < 3:
        return v
    k = np.hanning(n + 2)[1:-1]
    k /= k.sum()
    p = n // 2
    return np.convolve(np.pad(v, p, mode="edge"), k, "valid")


def peaks(v, gap, floor):
    """Highest points at least `gap` apart and above `floor`, in time order."""
    c = np.flatnonzero((v[1:-1] >= v[:-2]) & (v[1:-1] > v[2:])) + 1
    out = []
    for i in c[np.argsort(-v[c])]:
        if v[i] <= floor:
            break
        if all(abs(i - j) >= gap for j in out):
            out.append(int(i))
    return sorted(out)


def spectra(x):
    """Per-step measurements: loudness, bass, rising energy (attacks), tone colors, notes."""
    n = 1 + len(x) // HOP
    x = np.pad(x, (WIN // 2, WIN))
    w = np.hanning(WIN).astype("f4")
    f = np.fft.rfftfreq(WIN, 1 / SR)
    edges = np.geomspace(40, 10000, 41)
    fb = np.zeros((40, len(f)), "f4")
    for i in range(40):
        s = (f >= edges[i]) & (f < edges[i + 1])
        if not s.any():
            s = np.arange(len(f)) == np.argmin(abs(f - (edges[i] + edges[i + 1]) / 2))
        fb[i, s] = 1 / s.sum()
    note = np.zeros((12, len(f)), "f4")
    ok = (f > 80) & (f < 3000)
    note[(np.round(12 * np.log2(f[ok] / 440)).astype(int) + 9) % 12, np.flatnonzero(ok)] = 1
    mel, chroma, power = [], [], []
    for a in range(0, n, 2048):
        i = np.arange(a, min(n, a + 2048))[:, None] * HOP + np.arange(WIN)
        m = np.abs(np.fft.rfft(x[i] * w, axis=1)).astype("f4") / WIN * 4
        p = m * m
        mel.append(p @ fb.T)
        chroma.append(np.sqrt(p @ note.T))
        power.append(p.sum(1))
    return np.concatenate(mel), np.concatenate(chroma), np.concatenate(power)


def attack(x, t, reach=0.06):
    """The exact start of a hit near t, from the wave itself (steps of 2 ms)."""
    n = int(SR * 0.002)
    a = max(0, int((t - reach - 0.02) * SR))
    s = x[a : a + int((2 * reach + 0.04) * SR)]
    k = len(s) // n
    if k < 12:
        return t
    e = np.log10((s[: k * n].reshape(k, n) ** 2).mean(1) + 1e-7)
    c = np.concatenate([[0], np.cumsum(e)])
    w = 5
    rise = (c[2 * w :] - 2 * c[w:-w] + c[: -2 * w]) / w
    i = int(np.argmax(rise))
    return (a + (i + w) * n) / SR if rise[i] > 0.3 else t


def tempo_path(env):
    """Beat length over time. Follows tempo changes, and says how strongly the music repeats."""
    lags = np.arange(int(RATE * 60 / 200), int(RATE * 60 / 50) + 1)
    w = int(8 * RATE)
    hop = int(RATE)
    pad = np.pad(env - env.mean(), w // 2)
    rows = []
    for a in range(0, max(1, len(env)), hop):
        s = pad[a : a + w] * np.hanning(w)
        f = np.fft.rfft(s, 2 * w)
        ac = np.fft.irfft(f * np.conj(f))[:w]
        ac = ac / (ac[0] + 1e-9)
        two = np.minimum(2 * lags, w - 1)
        rows.append(ac[lags] + 0.5 * ac[two])
    ac = np.array(rows)
    bpm = 60 * RATE / lags
    prior = np.exp(-0.5 * (np.log2(bpm / 112) / 0.9) ** 2)
    sc = np.maximum(ac, 0) * prior
    jump = 12 * np.abs(np.log(lags[:, None] / lags[None]))
    best, back = sc[0].copy(), []
    for r in sc[1:]:  # the tempo may drift or change, but not flicker
        t = best[None] - np.minimum(jump, 0.9)
        back.append(t.argmax(1))
        best = t.max(1) + r
    k = [int(best.argmax())]
    for b in reversed(back):
        k.append(int(b[k[-1]]))
    k = np.array(k[::-1])
    strength = ac[np.arange(len(k)), k] / 1.5
    return np.interp(np.arange(len(env)), np.arange(len(k)) * hop, lags[k].astype(float)), np.clip(
        np.interp(np.arange(len(env)), np.arange(len(k)) * hop, strength), 0, 1
    )


def track(env, period):
    """Beats that sit on attacks and keep the local tempo."""
    n = len(env)
    score, prev = env.copy(), np.full(n, -1)
    for i in range(n):
        p = period[i]
        a, b = max(0, int(i - 2 * p)), int(i - p / 2)
        if b <= a:
            continue
        j = np.arange(a, b)
        t = score[a:b] - 100 * np.log((i - j) / p) ** 2 * 0.06
        k = int(t.argmax())
        if t[k] > 0:
            score[i] += t[k]
            prev[i] = a + k
    tail = int(n - 1.5 * period[-1])
    i = max(0, tail) + int(score[max(0, tail) :].argmax())
    out = []
    while i >= 0:
        out.append(i)
        i = prev[i]
    return np.array(out[::-1])


def novelty(F, half):
    """How different the next stretch is from the last one, at every point."""
    F = F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-9)
    n = len(F)
    out = np.zeros(n)
    g = np.exp(-((np.arange(half) / half) ** 2) * 2)
    for i in range(1, n):
        a, b = F[max(0, i - half) : i][::-1], F[i : i + half]
        u, v = g[: len(a)], g[: len(b)]
        out[i] = (
            np.linalg.norm((a * u[:, None]).sum(0) / u.sum() - (b * v[:, None]).sum(0) / v.sum())
            * min(1, len(a) / half * 1.5)
            * min(1, len(b) / half * 1.5)
        )
    return out


def read(path):
    t0 = time.time()
    x = decode(path)
    dur = len(x) / SR
    mel, chroma, power = spectra(x)
    n = len(power)
    T = np.arange(n) / RATE
    r2 = lambda v: round(float(v), 2)
    db = 10 * np.log10(power + 1e-9)
    top = np.percentile(db, 97)
    rel = np.maximum(db - top, -60)  # loudness against the song's own loud parts
    silent = top < -70
    logm = np.log10(1 + 3e5 * mel)
    d = np.maximum(0, logm[2:] - logm[:-2])
    d = np.pad(d, ((1, 1), (0, 0)))
    flux, low = d.mean(1), d[:, :9].mean(1)
    local = smooth(flux, 1.5)
    env = np.maximum(0, flux - local)
    env = env / (np.percentile(env, 99) + 1e-3) if not silent else env * 0
    env = np.minimum(env, 2)
    # ---- hits ----
    hits = []
    if not silent:
        strong = np.maximum(flux, 0) / (np.percentile(flux, 99.5) + 1e-3)
        wide = np.maximum(0, smooth(rel, 0.15)[np.minimum(n - 1, np.arange(n) + 7)] - smooth(rel, 0.15)[np.maximum(0, np.arange(n) - 7)])
        for i in peaks(env, 0.09 * RATE, 0.22):
            if flux[i] > 0.03:
                hits.append(
                    (attack(x, T[i]), float(min(1, 0.6 * strong[i] + 0.4 * min(1, wide[i] / 12))), float(low[i] / (flux[i] + 1e-6)))
                )
    # ---- beats ----
    period, rep = tempo_path(env) if len(hits) > 4 else (np.full(n, 43.0), np.zeros(n))
    beats = []
    sure = 0.0
    bpm = None
    changes = []
    if len(hits) > 6:
        b = track(env, period)
        ht = np.array([h[0] for h in hits])
        near = np.array([np.abs(ht - T[i]).min() for i in b])
        on = float((near < 0.06).mean())
        gaps = np.diff(T[b])
        even = float(np.clip(1 - 3 * np.median(np.abs(gaps - np.median(gaps)) / np.median(gaps)), 0, 1)) if len(gaps) > 3 else 0
        rep_ = float(np.median(rep))
        off = np.interp(T[b][:-1] + gaps / 2, T, env)
        mark = float(np.clip((np.median(np.interp(T[b], T, env)) - np.median(off)) / 0.4, 0, 1)) if len(gaps) else 0
        sure = round(
            float(
                np.clip(0.4 * min(1, rep_ / 0.45) + 0.35 * on + 0.15 * mark + 0.1 * even, 0, 1) * min(1, len(b) / 8) * min(1, rep_ / 0.2)
            ),
            2,
        )
        beats = [float(ht[np.abs(ht - T[i]).argmin()]) if m < 0.05 else float(T[i]) for i, m in zip(b, near)]
        60 * RATE / smooth(period, 2)
        bpm = (
            (lambda b, k: float(np.median(60 * k / (b[k:] - b[:-k]))))(np.array(beats), min(8, len(beats) - 1)) if len(beats) > 2 else None
        )
        if sure >= 0.45:  # stretches with their own tempo
            g = 60 / np.maximum(0.2, np.diff(beats))
            k = 4
            m = np.array([np.median(g[max(0, i - k) : i + k + 1]) for i in range(len(g))])
            a = 0
            for i in range(1, len(m) + 1):
                if i == len(m) or abs(m[i] / np.median(m[a:i]) - 1) > 0.06:
                    if i - a >= 6:
                        changes.append(
                            dict(start=r2(beats[a]), end=r2(beats[min(i, len(beats) - 1)]), bpm=round(float(np.median(g[a:i])), 1))
                        )
                    a = i
            changes = [c for i, c in enumerate(changes) if i == 0 or abs(c["bpm"] / changes[i - 1]["bpm"] - 1) > 0.05]
    steady = sure >= 0.45
    # ---- bars ----
    bars, meter, bar_sure = [], None, 0.0
    if steady and len(beats) >= 12:
        bi = np.clip((np.array(beats) * RATE).astype(int), 0, n - 1)
        lowv = np.array([low[max(0, i - 2) : i + 4].max() for i in bi])
        allv = np.array([flux[max(0, i - 2) : i + 4].max() for i in bi])
        ch = np.array([chroma[i:j].mean(0) for i, j in zip(bi, np.append(bi[1:], min(n, bi[-1] + 40))) if j > i] or [chroma[0]])
        ch = ch / (np.linalg.norm(ch, axis=1, keepdims=True) + 1e-9)
        turn = np.append(0, 1 - (ch[1:] * ch[:-1]).sum(1))
        turn = np.resize(turn, len(bi))
        z = lambda v: (v - v.mean()) / (v.std() + 1e-6) if v.std() > 0.02 * abs(v.mean()) + 1e-6 else v * 0
        v = z(lowv) + 0.8 * z(allv) + z(turn)
        opts = []
        for mt in (4, 3):
            s = [v[p::mt].mean() for p in range(mt)]
            o = np.argsort(s)[::-1]
            opts.append((s[o[0]] - s[o[1]] + (0.15 if mt == 4 else 0), mt, int(o[0]), s[o[0]] - s[o[1]]))
        opts.sort(reverse=True)
        _, meter, ph, lead = opts[0]
        bar_sure = round(float(np.clip(lead / 1.6, 0, 1) * min(1, sure / 0.7)), 2)
        if bar_sure >= 0.5:
            bars = beats[ph::meter]
        else:
            meter = None
    # ---- energy ----
    slow = smooth(rel, 1.2)
    busy = smooth(env, 2.0)
    bass = smooth(10 * np.log10(mel[:, :9].mean(1) + 1e-9), 1.2)
    bass = np.clip((bass - np.percentile(bass, 97) + 30) / 30, 0, 1)
    span = max(12, top - np.percentile(slow + top, 5))
    loud = np.clip(1 + slow / span, 0, 1)
    busyn = np.clip(busy / (np.percentile(busy, 95) + 1e-3), 0, 1) if not silent else busy
    energy = np.clip(0.62 * loud + 0.2 * busyn * loud + 0.18 * bass * loud, 0, 1)
    energy = energy * 0 if silent else energy
    # ---- pauses ----
    quick = smooth(rel, 0.1)
    quiet = quick < np.maximum(-46, np.minimum(-26, smooth(rel, 6) - 14))
    pauses = []
    i = 0
    at = np.array([h[0] for h in hits])
    while i < n:
        if quiet[i]:
            j = i
            while j < n and quiet[j]:
                j += 1
            near = np.diff(at[np.abs(at - T[i]) < 6]) if len(at) else at
            usual = float(np.median(near)) if len(near) > 2 else 0  # the space between dry beats is not a pause
            if T[min(j, n - 1)] - T[i] >= max(0.3, 1.6 * usual if usual < 1.5 else 0) and i > RATE * 0.5 and j < n - RATE * 0.5:
                pauses.append(dict(start=r2(T[i]), end=r2(attack(x, T[j - 1], 0.12)), seconds=r2(T[j - 1] - T[i])))
            i = j
        i += 1
    # ---- sections ----
    step = 0.5
    k = int(dur / step) or 1
    ix = lambda t: min(n - 1, int(t * RATE))
    lm = np.log10(mel + 1e-8)
    F = np.array(
        [
            np.concatenate(
                [
                    (m := lm[ix(i * step) : ix((i + 1) * step) + 1].mean(0)) - lm.mean(0),
                    0.8 * (c := chroma[ix(i * step) : ix((i + 1) * step) + 1].mean(0)) / (np.linalg.norm(c) + 1e-6) * 2,
                    [6 * energy[ix((i + 0.5) * step)], 3 * busyn[ix((i + 0.5) * step)]],
                ]
            )
            for i in range(k)
        ]
    )
    half = int(min(12, max(4, k // 6)))
    nov = novelty(np.hstack([F, np.full((k, 1), 1.0)]), half) if k > 6 and not silent else np.zeros(k)
    cuts = []
    grid = np.array(bars if len(bars) > 3 else beats if steady else [h[0] for h in hits if h[1] > 0.35])
    for i in peaks(nov, 5 / step, max(0.22, nov.mean() + 0.55 * nov.std())):
        t = i * step
        if len(grid) and np.abs(grid - t).min() < (1.3 if len(bars) > 3 else 0.7):
            t = float(grid[np.abs(grid - t).argmin()])
        if t > 2.5 and dur - t > 2.5 and all(abs(t - c) > 3 for c in cuts):
            cuts.append(t)
    # ---- sudden changes ----
    jumps = []
    w = int(1.2 * RATE)
    c1 = np.concatenate([[0], np.cumsum(_energy_db := np.maximum(rel, -45))])
    mean = lambda a, b: (c1[np.clip(b, 0, n)] - c1[np.clip(a, 0, n)]) / np.maximum(1, np.clip(b, 0, n) - np.clip(a, 0, n))
    I = np.arange(n)
    diff = mean(I, I + w) - mean(I - w, I)
    lasting = mean(I, I + 3 * w) - mean(I - 3 * w, I)
    short = mean(I + 4, I + 24) - mean(I - 24, I - 4)
    for i in peaks(np.where((T > 0.8) & (T < dur - 0.8), np.abs(diff), 0), 2 * RATE, 5):
        a = max(0, i - 26)
        j = a + int(np.abs(short[a : i + 26]).argmax())
        up = diff[i] > 0
        if abs(short[j]) > 4.5 and lasting[i] * diff[i] > 0 and abs(lasting[i]) > 4:
            jumps.append((attack(x, T[j], 0.12) if up else float(T[j]), float(diff[i]), up))
    # ---- builds and fades ----
    trend = smooth(rel, 3.0)
    ramps = []
    for sign, name in ((1, "crescendo"), (-1, "decrescendo")):
        v = trend * sign
        i = 0
        while i < n - 1:
            if v[i + 1] <= v[i]:
                i += 1
                continue
            j, hi, _fall = i, i, 0
            while j < n - 1 and v[hi] - v[j] < 1.2 and T[j] - T[hi] < 2.5:
                j += 1
                if v[j] > v[hi]:
                    hi = j
            rise, sec = v[hi] - v[i], T[hi] - T[i]
            if sec >= 3 and rise >= 5:  # a single jump is a drop, not a build
                mid = (v[(i + hi) // 2] - v[i]) / rise
                big = max([abs(q[1]) for q in jumps if T[i] - 0.5 <= q[0] <= T[hi] + 0.5], default=0)
                if big < 0.75 * rise or sec > 7:
                    steps = np.diff(v[i : hi + 1 : max(1, (hi - i) // 8)])
                    ramps.append(
                        dict(
                            kind=name,
                            start=r2(T[i]),
                            end=r2(T[hi]),
                            db=round(float(rise), 1),
                            confidence=r2(np.clip(0.35 + 0.4 * (steps > 0).mean() + min(0.25, rise / 60) - 0.1 * abs(mid - 0.5), 0, 1)),
                        )
                    )
            i = max(hi, i + 1)
    for r in ramps:  # the end is where it has arrived, not where the last bit of creep stops
        a, b = ix(r["start"]), ix(r["end"])
        near = [t for t, v, up in jumps if up == (r["kind"] == "crescendo") and r["start"] + 2 < t < r["end"] + 1.5]
        v = smooth(rel, 1.0)[a : b + 1] * (1 if r["kind"] == "crescendo" else -1)
        r["end"] = r2(max(near)) if near else r2(T[a + int(np.argmax(v >= v[0] + 0.97 * (v.max() - v[0])))])
    ramps = [r for r in ramps if r["end"] - r["start"] >= 2.5]
    ramps.sort(key=lambda r: r["start"])
    for t, v, up in jumps:  # a sudden change always starts a new section
        if t > 2.5 and dur - t > 2.5 and abs(v) > 7:
            cuts = [c for c in cuts if abs(c - t) > 3]
            cuts.append(t)
    cuts = sorted(cuts)  # when a rhythm starts inside a long quiet part, that is a new part too
    for a, b in zip([0.0, *cuts], [*cuts, dur]):
        h = [q[0] for q in hits if a <= q[0] < b and q[1] > 0.06]
        t = next(
            (
                h[i]
                for i in range(len(h) - 5)
                if h[i + 5] - h[i] < 5 and h[i] - a > 5 and b - h[i] > 5 and sum(q < h[i] for q in h) / (h[i] - a) < 0.4 * 6 / 5
            ),
            None,
        )
        if t and t > a:
            cuts = sorted([*cuts, float(grid[np.abs(grid - t).argmin()]) if len(grid) and np.abs(grid - t).min() < 1.1 else t])
    edges = [0.0, *cuts, dur]
    # ---- peaks of the song: strong, but also prepared and new. Not simply the loudest second. ----
    ev = []
    en = lambda a, b: float(energy[ix(max(0, a)) : max(ix(max(0, a)) + 1, ix(min(dur, b)))].mean())
    cand = (
        [(t, "drop", v) for t, v, up in jumps if up]
        + [(r["end"], "arrival", 0) for r in ramps if r["kind"] == "crescendo"]
        + [(c, "section", 0) for c in cuts]
    )
    for t, why, v in cand:
        if t < 3 or dur - t < 1.5:
            continue
        gap = next((p["seconds"] for p in pauses if abs(p["end"] - t) < 0.3), 0)
        after, before = en(t, t + 3), en(t - gap - 3, t - gap - 0.3)
        far = en(t - gap - 9, t - gap - 4) if t > 5 + gap else before  # coming back after a pause is only a peak if it comes back stronger
        build = max(
            [r["db"] for r in ramps if r["kind"] == "crescendo" and r["start"] < t and t - 2.5 <= r["end"] + 2.5 and r["end"] <= t + 3.5],
            default=0,
        )
        s = (
            0.5 * after
            + 0.25 * np.clip((after - min(before, far)) * 2, 0, 1)
            + 0.15 * min(1, build / 14)
            + 0.1 * (np.interp(t, np.arange(k) * step, nov) / (nov.max() + 1e-6))
        )
        tt = t
        if why != "drop":  # land on the clearest hit close by
            q = [(h[1] - 0.25 * abs(h[0] - t), h[0]) for h in hits if abs(h[0] - t) < 1.2]
            tt = max(q)[1] if q else t
        ev.append(dict(t=tt, s=float(s), kind=why, after=after, lift=after - before))
    ev.sort(key=lambda e: -e["s"])
    climax = []
    sharp = np.array([h[0] for h in hits]) if hits else np.zeros(0)
    for e in ev:
        if len(climax) >= 6 or silent:
            break
        if (
            e["after"] > 0.55
            and (e["lift"] > (0.14 if e["kind"] == "section" else 0.06) or e["kind"] == "arrival")
            and all(abs(e["t"] - c["time"]) > 6 for c in climax)
            and (not climax or e["s"] > 0.62 * climax[0]["score"])
        ):
            exact = len(sharp) > 0 and np.abs(sharp - e["t"]).min() < 0.03
            climax.append(
                dict(
                    time=round(float(e["t"]), 3),
                    score=r2(e["s"]),
                    how=dict(drop="sudden lift", arrival="top of a build", section="new, stronger part")[e["kind"]],
                    plus_minus=0.02 if exact else 0.5,
                    confidence=r2(np.clip(e["s"] * (1 if exact else 0.75), 0, 0.95)),
                )
            )
    if not climax and not silent and energy.max() - np.percentile(energy, 10) > 0.15:
        i = int(energy.argmax())
        climax = [
            dict(time=r2(T[i]), score=r2(energy[i] * 0.6), how="strongest passage, no clear arrival", plus_minus=1.5, confidence=0.35)
        ]
    # ---- sections in words ----
    secs = []
    lo, hi = (np.percentile(energy, 10), np.percentile(energy, 95)) if not silent else (0, 1)
    for a, b in zip(edges, edges[1:]):
        e = en(a, b)
        rel_e = float(np.clip((e - lo) / (hi - lo + 1e-6), 0, 1)) if hi - lo > 0.12 else 0.5
        s0, s1 = en(a, a + (b - a) / 3), en(b - (b - a) / 3, b)
        move = "rising" if s1 - s0 > 0.09 else "falling" if s0 - s1 > 0.09 else "level"
        mid = slice(ix(a), max(ix(a) + 1, ix(b)))
        dens = sum(a <= h[0] < b and h[1] > 0.2 for h in hits) / max(0.5, b - a)
        secs.append(
            dict(
                start=round(a, 3),
                end=round(b, 3),
                energy=r2(rel_e),
                level="low" if rel_e < 0.35 else "medium" if rel_e < 0.7 else "high",
                trend=move,
                hits_per_second=r2(dens),
                bass=r2(bass[mid].mean()),
                bright=r2(np.clip((lm[mid][:, 25:].mean() - lm[mid][:, :15].mean() + 3.5) / 4, 0, 1)),
            )
        )
    first = min((c["time"] for c in climax), default=dur * 0.7)
    for i, s in enumerate(secs):
        peak = any(s["start"] - 0.3 <= c["time"] < s["end"] - 0.3 for c in climax)
        last = i == len(secs) - 1
        drop = i and s["energy"] < secs[i - 1]["energy"] - 0.2
        s["name"] = (
            "quiet"
            if silent
            else "ending"
            if last and i and not (peak and s["trend"] == "level" and s["energy"] > 0.8)
            else "introduction"
            if i == 0 and s["level"] != "high"
            else "climax"
            if peak and s["level"] == "high"
            else "breakdown"
            if drop and s["level"] != "high" and s["start"] > first
            else "build"
            if s["trend"] == "rising"
            else "intense"
            if s["level"] == "high"
            else "calm"
            if s["level"] == "low"
            else "developing"
        )
        s["visuals"] = dict(
            quiet="any; the song gives no lead",
            introduction="atmosphere, anticipation, establishing shots",
            build="approach, travel, progressive reveal",
            climax="biggest reveal, spectacular scenery, strong movement",
            breakdown="intimate moments, details, natural sound",
            calm="reflection, people, slow nature",
            developing="walking, travel, food, daily life",
            intense="movement, action, fast variety",
            ending="sunset, departure, last landscape; let it breathe",
        )[s["name"]]
        calm = float(np.clip(1 - 0.6 * s["energy"] - 0.15 * min(3, s["hits_per_second"]), 0, 1))
        s["feel"] = dict(
            intensity=s["energy"],
            calm=r2(calm),
            anticipation=r2(
                np.clip(
                    0.25
                    + (0.45 if s["trend"] == "rising" else 0)
                    + (0.2 if i + 1 < len(secs) and secs[i + 1]["energy"] > s["energy"] + 0.15 else 0),
                    0,
                    1,
                )
            ),
            release=r2(
                np.clip(
                    (0.6 if i and secs[i - 1]["trend"] == "rising" and s["energy"] >= secs[i - 1]["energy"] else 0.1)
                    + (0.3 if s["trend"] == "falling" else 0),
                    0,
                    1,
                )
            ),
        )
    # ---- phrases ----
    phrases = []
    if len(bars) > 4:
        for a, b in zip(edges, edges[1:]):
            q = [t for t in bars if a - 0.1 <= t < b - 0.5]
            phrases += q[::4]
    else:  # no clear bars: breathe where the music does
        v = -smooth(rel, 0.4) * 0.05 + np.interp(T, np.arange(k) * step, nov)
        phrases = [float(T[i]) for i in peaks(v - v.min(), 3.5 * RATE, np.percentile(v - v.min(), 70))]
        phrases = sorted(
            {round(float(sharp[np.abs(sharp - p).argmin()]) if len(sharp) and np.abs(sharp - p).min() < 0.5 else p, 3) for p in phrases}
            | {round(e, 3) for e in edges[1:-1]}
        )
    held = []
    i = 0
    soft = (busyn < 0.25) & (slow > -30) & (T > 0.5)
    while i < n:
        if soft[i]:
            j = i
            while j < n and soft[j]:
                j += 1
            if T[j - 1] - T[i] > 3:
                held.append(dict(start=r2(T[i]), end=r2(T[j - 1])))
            i = j
        i += 1
    acc = []
    for t, s, b in sorted(hits, key=lambda h: -h[1]):
        if s < 0.45 or len(acc) >= max(8, dur / 3):
            break
        if all(abs(t - a["time"]) > 0.8 for a in acc):
            acc.append(dict(time=round(t, 3), strength=r2(s), low=b > 0.33 * 3))
    end = float(T[max([i for i in range(0, n, 8) if rel[i] > -35], default=n - 1)])
    fade = max([r["db"] for r in ramps if r["kind"] == "decrescendo" and r["end"] > end - 4], default=0)
    last_hit = max([h[0] for h in hits if h[1] > 0.3], default=end)
    c = chroma.mean(0)
    c = c / (c.sum() + 1e-9)
    ks = (
        sorted(
            [(float(np.corrcoef(np.roll(p, i), c)[0, 1]), KEYS[i], m) for i in range(12) for p, m in ((MAJOR, "major"), (MINOR, "minor"))],
            reverse=True,
        )
        if c.std() > 1e-6
        else [(0, None, None)] * 2
    )
    ks_sure = float(np.clip((ks[0][0] - ks[1][0]) * 6, 0, 1) * max(0, ks[0][0]))
    e = float(energy.mean())
    mood = (
        "none"
        if silent
        else ("bright" if ks[0][2] == "major" else "wistful") + (", powerful" if e > 0.7 else ", gentle" if e < 0.45 else ", moving")
        if ks_sure > 0.15
        else "powerful"
        if e > 0.7
        else "gentle"
        if e < 0.45
        else "moderate"
    )
    curve = [round(float(energy[ix(i * 0.5) : ix(i * 0.5 + 0.5) + 1].mean()), 3) for i in range(int(np.ceil(dur * 2)))]
    q = max(1, len(x) // 600)
    wave = [round(float(v), 2) for v in np.abs(x[: q * (len(x) // q)]).reshape(-1, q).max(1) / (np.abs(x).max() + 1e-9)]
    notes = []
    if silent:
        notes.append("This file is almost silent.")
    elif not steady:
        notes.append("No reliable beat. Cuts follow hits, phrases and changes in loudness.")
    elif not bars:
        notes.append("The beat is clear, but not where each bar starts.")
    if len(changes) > 1:
        notes.append("The tempo changes: " + ", ".join(f"{q['bpm']:g} from {q['start']:g} s" for q in changes))
    return dict(
        version=VERSION,
        seconds=round(dur, 3),
        bpm=round(bpm, 1) if bpm and steady else None,
        beat_confidence=sure,
        tempo_changes=changes if len(changes) > 1 else [],
        meter=meter if bars else None,
        bar_confidence=bar_sure,
        beats=[round(b, 3) for b in beats] if steady else [],
        bars=[round(b, 3) for b in bars],
        phrases=[round(float(p), 3) for p in phrases if 0.3 < p < dur - 0.3],
        sections=secs,
        ramps=ramps,
        drops=[dict(time=round(float(t), 3), db=round(v, 1)) for t, v, up in jumps if up],
        falls=[dict(time=round(float(t), 3), db=round(v, 1)) for t, v, up in jumps if not up],
        pauses=pauses,
        climaxes=climax,
        accents=sorted(acc, key=lambda a: a["time"]),
        hits=[[round(t, 3), r2(s)] for t, s, _ in hits],
        held=held,
        ending=dict(time=r2(end), last_hit=r2(last_hit), how="fades out" if fade > 8 else "stops"),
        key=f"{ks[0][1]} {ks[0][2]}" if ks_sure > 0.15 else None,
        key_confidence=r2(ks_sure),
        mood=mood,
        mood_confidence=r2(min(0.6, 0.3 + 0.3 * ks_sure)),
        energy=curve,
        wave=wave,
        notes=notes,
        took=round(time.time() - t0, 2),
    )


def digest(path):
    h = hashlib.sha1(usedforsecurity=False)
    with open(path, "rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()


def get(path):
    """The saved map of this song, or a new one. The same song is never read twice, even if it was moved."""
    p = Path(path).expanduser()
    if not p.is_file():
        raise ValueError(f"No music file at {p}")
    c = core.db()
    k = digest(p)
    r = c.execute("SELECT data FROM music WHERE id=? AND version=?", (k, VERSION)).fetchone()
    if r:
        c.execute("UPDATE music SET path=? WHERE id=?", (str(p), k))
        c.commit()
        return dict(json.loads(r["data"]), id=k, path=str(p), saved=True)
    m = read(p)
    c.execute(
        "INSERT OR REPLACE INTO music VALUES(?,?,?,?,?,?)", (k, str(p), p.stem, VERSION, time.time(), json.dumps(m, separators=(",", ":")))
    )
    c.commit()
    return dict(m, id=k, path=str(p), saved=False)


def brief(m, start=0, end=None, detail=False):
    """The short form for an assistant: parts and turning points, no waveform and no beat lists."""
    end = end or m["seconds"]
    inside = lambda t: start <= t < end
    out = dict(
        music=m["id"][:12],
        file=Path(m["path"]).name,
        seconds=m["seconds"],
        bpm=m["bpm"],
        beat_confidence=m["beat_confidence"],
        tempo_changes=m["tempo_changes"],
        bar_confidence=m["bar_confidence"],
        key=m["key"],
        mood=m["mood"],
        mood_confidence=m["mood_confidence"],
        sections=[
            {
                k: s[k]
                for k in (
                    "start",
                    "end",
                    "name",
                    "level",
                    "trend",
                    "visuals",
                    *(("energy", "feel", "hits_per_second", "bass") if detail else ()),
                )
            }
            for s in m["sections"]
            if s["end"] > start and s["start"] < end
        ],
        climaxes=[c for c in m["climaxes"] if inside(c["time"])],
        ramps=[r for r in m["ramps"] if r["end"] > start and r["start"] < end],
        drops=[d for d in m["drops"] if inside(d["time"])],
        pauses=[p for p in m["pauses"] if inside(p["start"])],
        ending=m["ending"],
        notes=m["notes"],
    )
    if detail:
        out.update(
            phrases=[p for p in m["phrases"] if inside(p)],
            accents=[a for a in m["accents"] if inside(a["time"])],
            held=m["held"],
            falls=m["falls"],
            bars=[b for b in m["bars"] if inside(b)][:120],
        )
    return {k: v for k, v in out.items() if v not in (None, [], "")}
