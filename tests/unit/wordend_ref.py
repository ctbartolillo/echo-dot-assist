#!/usr/bin/env python3
"""wordend.c against tools/wakealign/wordend.py (numpy): random networks and the shipped wakealign/wordend.wae on windows of
noise, tones, silence and full scale.  A window of another length gets no answer; a .wae cut short, longer, of another
version or size, or with a NaN is refused.
  wordend_ref.py build/wordend_test"""
import os, shutil, struct, subprocess, sys, tempfile
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools", "wakealign"))
import wordend

BIN = sys.argv[1]; bad = 0
rng = np.random.default_rng(7); tmp = tempfile.mkdtemp(); at = lambda n: os.path.join(tmp, n)


def say(ok, text):
    global bad
    print(("ok   " if ok else "FAIL ") + text); bad |= not ok


def window(n=wordend.WINDOW):
    """bursts of tones and noise, each of its own level, over a floor"""
    t = np.arange(n) / 16000; x = rng.normal(0, 10 ** rng.uniform(0, 2.5), n)
    for _ in range(int(rng.integers(2, 9))):
        a, b = np.sort(rng.integers(0, n, 2)); lv = 10 ** rng.uniform(2, 4)
        x[a:b] += lv * (np.sin(2 * np.pi * rng.uniform(80, 7000) * t[a:b]) if rng.random() < .6 else rng.normal(0, 1, b - a))
    return np.clip(x, -32768, 32767).astype("<i2")


def run(wae, xs):
    files = [at(f"x{i}.raw") for i in range(len(xs))]
    for f, x in zip(files, xs): x.tofile(f)
    r = subprocess.run([BIN, wae] + files, capture_output=True, text=True)
    return r.returncode, [int(v) for v in r.stdout.split()]


def net(hid, layers):
    return [rng.normal(0, 1 / np.sqrt(s[0]), s) if len(s) == 2 else rng.normal(0, .3, s) for s in wordend.shapes(hid, layers)]


n = same = 0; worst = 0
for hid, steps in ((16, (1,)), (16, (1, 2, 4)), (32, (3, 1, 7, 2)), (48, (1, 2, 4, 8, 16)), (128, (1, 2, 4, 8, 16, 32, 5, 9))):
    wordend.write(at("r.wae"), net(hid, len(steps)), steps); r = wordend.read(at("r.wae")); xs = [window() for _ in range(12)]
    code, out = run(at("r.wae"), xs)
    if code or len(out) != 12: say(False, f"{hid} units, steps {steps}: exit {code}"); continue
    d = [abs(a - wordend.answer(*r, x)) for a, x in zip(out, xs)]; n += 12; same += sum(v == 0 for v in d); worst = max(worst, *d)
say(n == 60 and same >= 57, f"random networks: the same sample in {same} of {n}, off by {worst // 16} ms at most")

ship = os.path.join(ROOT, "wakealign", "wordend.wae"); r = wordend.read(ship)
xs = [window() for _ in range(40)] + [np.zeros(wordend.WINDOW, "<i2"), np.where(np.arange(wordend.WINDOW) % 40 < 20, 32767, -32768).astype("<i2")]
code, out = run(ship, xs); d = [abs(a - wordend.answer(*r, x)) for a, x in zip(out, xs)]
say(code == 0 and len(out) == 42 and sum(v == 0 for v in d) >= 40 and max(d) <= 640, f"wakealign/wordend.wae: the same in {sum(v == 0 for v in d)} of 42, off by {max(d) // 16} ms at most")
code, out = run(ship, [window(wordend.WINDOW - 3200), window(wordend.WINDOW + 1), window()[:0]])
say(code == 0 and out == [-1] * 3, "a window of another length (just after the start): no answer")

data = open(ship, "rb").read(); put = lambda o, v: data[:o] + v + data[o + 4:]; u = lambda v: struct.pack("<I", v)
cases = [data[:c] for c in (0, 3, 19, 30, len(data) - 4, len(data) - 1)] + [data + b"\0", b"X" + data[1:], put(4, u(1)), put(8, u(24)), put(12, u(1 << 30)),
         put(12, u(40)), put(16, u(0)), put(16, u(9)), put(20, u(0)), put(20, u(1 << 31)), put(4000, struct.pack("<f", float("nan")))]
refused = 0
for c in cases: open(at("bad.wae"), "wb").write(c); refused += run(at("bad.wae"), xs[:1])[0] == 2
say(refused == len(cases) and run(at("none.wae"), xs[:1])[0] == 2, f"cut short, altered or missing: refused, {refused} of {len(cases)}")
shutil.rmtree(tmp)
sys.exit(bad)
