#!/usr/bin/env python3
"""The word end network (src/hassmic/wordend.h) in numpy: the reference for wordend.c, and the .wae file's writer.
  .wae: "HMWE", u32 version 2, inputs 53, units H, layers L, the L layers' steps between the 5 frames they join;
  f32 w[53][H], b[H], for each layer w[5 H][H], b[H], then out[H]
  wordend.py <file.wae> <window.raw>: the sample of the window (16 kHz, s16le, 24,000 before Pryon's end and 8,000
  after) where the command starts"""
import struct, sys
import numpy as np

WINDOW, HOP, PRYON, F0, FIRST = 32000, 160, 150, 40, 90
NMEL, POS, WIDE = 40, range(-40, 49, 8), 5
NIN = NMEL + len(POS) + 1


def shapes(hid, layers): return [(NIN, hid), (hid,)] + [(WIDE * hid, hid), (hid,)] * layers + [(hid,)]


def write(path, net, steps):
    """net: the arrays in shapes()'s order, as trained (the last one may be hid x 1)"""
    hid = net[0].shape[1]; net = [np.asarray(a, "<f4") for a in net]; net[-1] = net[-1].reshape(-1)
    if [a.shape for a in net] != shapes(hid, len(steps)) or not all(np.isfinite(a).all() for a in net): raise ValueError("not such a network")
    with open(path, "wb") as f:
        f.write(b"HMWE" + struct.pack(f"<{4 + len(steps)}I", 2, NIN, hid, len(steps), *steps) + b"".join(a.tobytes() for a in net))


def read(path):
    d = open(path, "rb").read(); v, nin, hid, layers = struct.unpack("<4I", d[4:20])
    if d[:4] != b"HMWE" or v != 2 or nin != NIN: raise ValueError(path)
    steps = struct.unpack(f"<{layers}I", d[20:20 + 4 * layers]); a = np.frombuffer(d[20 + 4 * layers:], "<f4"); net = []
    for s in shapes(hid, layers): n = int(np.prod(s)); net.append(a[:n].reshape(s)); a = a[n:]
    if len(a): raise ValueError(path)
    return net, steps


def picture(pcm):
    """log mel power per 10 ms from frame F0 on, its mean taken out"""
    mel = lambda f: 2595 * np.log10(1 + f / 700); e = 700 * (10 ** (np.linspace(mel(60), mel(7800), NMEL + 2) / 2595) - 1)
    f = np.arange(257) * 16000 / 512; bands = np.maximum(0, np.minimum((f - e[:-2, None]) / np.diff(e)[:-1, None], (e[2:, None] - f) / np.diff(e)[1:, None]))
    x = np.pad(np.asarray(pcm, float), (120, 400)); i = np.arange(F0, WINDOW // HOP)[:, None] * HOP + np.arange(400)
    m = np.log(np.abs(np.fft.rfft(x[i] * np.hanning(400), 512)) ** 2 @ bands.T + 1e3)
    return (m - m.mean()) / 4


def chances(net, steps, pcm):
    """per frame from FIRST on: the chance that the command starts there"""
    q = np.arange(F0, WINDOW // HOP) - PRYON; bumps = np.exp(-((q[:, None] - np.array(POS)) / 8) ** 2 / 2); bumps[:FIRST - F0] = 0
    h = np.maximum(np.hstack([picture(pcm), bumps, q[:, None] / 50]) @ net[0] + net[1], 0); n = len(h)
    for k, d in enumerate(steps):
        z = np.pad(h, ((2 * d, 2 * d), (0, 0)))
        h = h + np.maximum(np.hstack([z[j * d:j * d + n] for j in range(WIDE)]) @ net[2 + 2 * k] + net[3 + 2 * k], 0)
    s = (h @ net[-1])[FIRST - F0:]; p = np.exp(s - s.max())
    return p / p.sum()


def answer(net, steps, pcm):
    """the sample of the window where the command starts"""
    p = chances(net, steps, pcm); c = np.concatenate([[0], np.cumsum(p)]); n = len(p); t = np.arange(n)
    m = c[np.minimum(t + 3, n)] - c[np.maximum(t - 2, 0)]; k = np.flatnonzero(m >= m.max() - 1e-3)
    return (min(int(k[len(k) // 2]) + 2, n - 1) + FIRST) * HOP


if __name__ == "__main__":
    print(answer(*read(sys.argv[1]), np.fromfile(sys.argv[2], "<i2")))
