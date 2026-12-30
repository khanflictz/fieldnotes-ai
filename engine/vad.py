"""Is somebody talking? Silero's small speech detector, run with numpy so the app needs no Torch. Weights: vad.npz."""

import wave
import numpy as np
import core

_w = None


def load():
    global _w
    if _w is None:
        _w = dict(np.load(core.RES / "vad.npz"))
    return _w


def _conv(x, w, b, stride):
    """x: (T, channels, n). One-dimensional convolution, padding 1, then ReLU."""
    x = np.pad(x, ((0, 0), (0, 0), (1, 1)))
    v = np.lib.stride_tricks.sliding_window_view(x, w.shape[2], axis=2)[:, :, ::stride]
    y = np.einsum("tcnk,ock->ton", v, w, optimize=True) if v.shape[2] > 1 else (v.reshape(len(v), -1) @ w.reshape(len(w), -1).T)[:, :, None]
    return np.maximum(y + b[None, :, None], 0)


def probabilities(pcm):
    """Speech probability for every 32 ms of 16 kHz mono float audio."""
    w = load()
    n = -(-len(pcm) // 512)
    x = np.pad(pcm.astype("f4"), (64, n * 512 - len(pcm)))
    if not n:
        return np.zeros(0, "f4")
    out = np.zeros(n, "f4")
    h = c = np.zeros(128, "f4")
    basis = w["basis"]
    K = basis.shape[0] // 2
    for a in range(0, n, 2000):
        fr = np.stack([x[i * 512 : i * 512 + 576] for i in range(a, min(n, a + 2000))])
        fr = np.pad(fr, ((0, 0), (0, 64)), mode="reflect")
        s = np.lib.stride_tricks.sliding_window_view(fr, 256, axis=1)[:, ::128] @ basis.T  # (T, frames, 2K)
        z = np.sqrt(s[..., :K] ** 2 + s[..., K:] ** 2).transpose(0, 2, 1)
        for i, st in enumerate((1, 2, 2, 1)):
            z = _conv(z, w[f"w{i}"], w[f"b{i}"], st)
        for t, v in enumerate(z[:, :, 0]):
            g = w["ih"] @ v + w["bih"] + w["hh"] @ h + w["bhh"]
            i_, f, k, o = g[:128], g[128:256], g[256:384], g[384:]
            sig = 1 / (1 + np.exp(-np.concatenate([i_, f, o])))
            c = sig[128:256] * c + sig[:128] * np.tanh(k)
            h = sig[256:] * np.tanh(c)
            out[a + t] = 1 / (1 + np.exp(-(w["wo"] @ np.maximum(h, 0) + w["bo"])))
    return out


def read(path):
    with wave.open(str(path), "rb") as f:
        return np.frombuffer(f.readframes(f.getnframes()), "<i2").astype("f4") / 32768


def regions(p, on=0.5, off=0.35, gap=0.6, least=0.25, pad=0.2):
    """[(start, end)] in seconds where talking is likely. Short gaps are bridged."""
    out, open_, F = [], None, 0.032
    for i, v in enumerate(p):
        if open_ is None and v >= on:
            open_ = i
        elif open_ is not None and v < off:
            out.append([open_ * F, i * F])
            open_ = None
    if open_ is not None:
        out.append([open_ * F, len(p) * F])
    out = [r for r in out if r[1] - r[0] >= least]
    m = []
    for r in out:
        if m and r[0] - m[-1][1] < gap:
            m[-1][1] = r[1]
        else:
            m.append(list(r))
    end = len(p) * F
    return [(max(0, a - pad), min(end, b + pad)) for a, b in m]
