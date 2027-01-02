"""The sky search, version 5 (spec/sky-search.md sections 29 to 31): short brightenings that repeat. A batch names
light curve files of the public archive, as in version 2 (archive.py). The miner reads each file at the cadence of the
archive, one slot per ten minutes, and the search of version 1 runs on those slots with a grid of its own.

    python pulse.py BATCH RESULT        the result file of a batch of version 5, the files read from the archive
    python pulse.py --check             the self-check, without network
    python pulse.py --vectors           rewrites vectors/sky-search-pulse.txt

A star with a dark, compact companion brightens for 10 to 40 minutes once per orbit, when the companion passes in
front and bends the light of the star toward us. An hourly slot hides a pulse that short, and the cleaning of version
2 removes what rises. Here nothing that rises is removed, and the slots change sign, so the box search that looks for
dips finds the brightenings.
"""
import os
import sys

import numpy as np

import archive as A
import sky_ref as S
from prepare import SCALE, T

VERSION = 5
PER_DAY = 144  # slots in a day
GRID = S.PULSE_GRID


def scatter(v):
    return 1.4826 * np.median(np.abs(v - np.median(v)))


def slots(t, f):
    """(int8 per ten minutes, time of slot 0 in days, scatter) of a light curve around 1, section 30: a running median
    of a quarter of a day removed, the deep dips and the edges of the gaps dropped, every rise kept, and the sign
    changed: a brightening is a negative slot"""
    flat = T.flatten(t, f, 0.25)
    keep = flat > np.median(flat) - 4 * scatter(flat)
    gaps = np.flatnonzero(np.diff(t) > 0.3)
    for a, b in zip(np.concatenate([[t[0]], t[gaps + 1]]), np.concatenate([t[gaps], [t[-1]]])):
        keep &= ~(((t >= a) & (t < a + 1.0)) | ((t > b - 0.25) & (t <= b)))
    k = np.floor((t[keep] - t[0]) * PER_DAY + 0.5).astype(int)  # the slot a time is nearest to
    x = np.full(k.max() + 1, S.NO_DATA, np.int64)
    used = np.unique(k)
    med = np.array([np.median(flat[keep][k == i]) for i in used])
    sigma = scatter(med) or 1e-4
    x[used] = np.clip(np.rint(-med / sigma * SCALE), -127, 127)
    if x.size > GRID.max_slots:
        raise ValueError("more than %d slots" % GRID.max_slots)
    return x.astype(np.int8), float(t[0]), float(sigma)


JOB = A.Job(VERSION, slots, GRID)


def run_list(raw, get=A.fetch):
    """the result file of a batch of version 5"""
    return A.run_list(raw, get, JOB)


def read_result(raw):
    """(batch hash, records) of a result of version 5"""
    return A.read_result(raw, VERSION, A.MOST_ITEMS, GRID.max_slots)


def box(entry):
    """(period, middle of the first box after slot 0, duration) of an entry, in days from the time of slot 0"""
    _, p, start, q = entry
    width = GRID.widths[q] * GRID.bin
    return p / S.UNIT / PER_DAY, (start * GRID.bin + width / 2 - S.UNIT / 2) / S.UNIT / PER_DAY, width / S.UNIT / PER_DAY


VECTOR_FILES = [  # key, seed, points, cadence in minutes, TESS magnitude, TIC, points of a pulse, its factor
    ("s0050/p/ten.fits", 5, 3400, 10, 15.0, 123, 3, 1.03), ("s0012/p/thirty.fits", 6, 1300, 30, 14.25, 456, 2, 1.03),
    ("s0050/p/bright.fits", 7, 3400, 10, 12.0, 789, 3, 1.03), ("s0050/p/short.fits", 8, 500, 10, 15.5, 1011, 3, 1.03)]


def vectors(path):
    """writes vectors/sky-search-pulse.txt: the files, a batch of version 5 that names them, and its result"""
    files = {A.PREFIX + k: A.synthetic(*v) for k, *v in VECTOR_FILES}
    files[A.PREFIX + "s0050/p/broken.fits"] = b"SIMPLE  =                    T" + b" " * 100
    items = [(k, False) for k in files] + [(A.PREFIX + "s0050/p/ten.fits", True), (A.PREFIX + "s0050/p/gone.fits", False)]
    raw = A.write_list(items, VERSION)
    result = run_list(raw, files.get)
    _, recs = read_result(result)
    with open(path, "w", newline="\n") as f:
        f.write("neb-sky-search-pulse-vectors 1\n")
        for k, *v in VECTOR_FILES:
            f.write("file %s %s\n" % (A.PREFIX + k, " ".join(map(str, v))))
        f.write("bytes %s %s\n" % (A.PREFIX + "s0050/p/broken.fits", files[A.PREFIX + "s0050/p/broken.fits"].hex()))
        for (k, flipped), r in zip(items, recs):
            f.write("record %s %d %d %d %s\n" % (k, flipped, r["status"], len(r["slots"]), S.blake3(r["bytes"]).hex()))
        f.write("batch %s %s\n" % (raw.hex(), S.blake3(result).hex()))
    return [(r["status"], len(r["slots"]), round(box(r["entries"][0])[0], 4)) for r in recs]


def check():
    rng = np.random.default_rng(5)
    t = 2400.0 + np.arange(3700) * (10 / 1440)
    t = t[(t < 2412.0) | (t > 2413.2)]  # the gap between the two orbits of a sector
    f = 1000.0 * (1 + 0.01 * rng.standard_normal(t.size))
    f[((t - 2401.3) % 2.31) < 0.021] *= 1.04  # three points 4% brighter every 2.31 days
    f[((t - 2400.9) % 1.7) < 0.1] *= 0.8  # and an eclipse of 20%, which must not hide them
    good = A.fits(t, f.astype(np.float32))
    files = {A.PREFIX + "s0050/a/good.fits": good, A.PREFIX + "s0050/a/bright.fits": A.fits(t, f.astype(np.float32), tmag=12.0),
             A.PREFIX + "s0050/a/short.fits": A.fits(t[:500], f[:500].astype(np.float32)), A.PREFIX + "s0050/a/bad.fits": b"SIMPLE  =" + b" " * 3000}
    items = [(k, False) for k in files] + [(A.PREFIX + "s0050/a/good.fits", True), (A.PREFIX + "s0050/a/gone.fits", False)]
    raw = A.write_list(items, VERSION)
    assert A.read_list(raw, VERSION) == items
    result = run_list(raw, files.get)
    batch, recs = read_result(result)
    assert batch == S.blake3(raw) and [r["status"] for r in recs] == [A.SEARCHED, A.NOT_FAINT, A.TOO_FEW, A.UNREADABLE, A.SEARCHED, A.MISSING]
    period, middle, duration = box(recs[0]["entries"][0])
    assert abs(period - 2.31) < 0.01 and duration <= 45 / 1440, (period, duration)
    # the middle of the box falls on the pulses: 1.3 days after the first time, plus half a pulse, every period
    late = (middle - 1.3105 + period / 2) % period - period / 2
    assert abs(late) < 15 / 1440, late
    assert (recs[4]["slots"] == A.flip(recs[0]["slots"])).all() and recs[0]["tic"] == 123
    assert all(S.slow_score(recs[0]["slots"], p, a, q, GRID) == s for s, p, a, q in recs[0]["entries"] if s)
    # the flipped copy looks for what dims: the eclipses are cleaned out, so nothing stands as high as the pulses
    assert recs[4]["entries"][0][0] < recs[0]["entries"][0][0] / 2, (recs[4]["entries"][0], recs[0]["entries"][0])
    for bad in (raw + b"x", raw.replace(b"\x05\0", b"\x02\0", 1)):
        try:
            A.read_list(bad, VERSION)
            raise AssertionError("a bad list was read")
        except ValueError:
            pass
    try:
        A.read_result(result)  # a result of version 5 is not one of version 2
        raise AssertionError("a result of version 5 read as version 2")
    except ValueError:
        pass
    print("ok: %d periods, best period %.4f d, box of %.0f minutes, %d slots, %d bytes of result" % (
        GRID.periods.size, period, duration * 1440, len(recs[0]["slots"]), len(result)))


if __name__ == "__main__":
    if sys.argv[1:] == ["--check"]:
        check()
    elif sys.argv[1:] == ["--vectors"]:
        print(vectors(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "vectors", "sky-search-pulse.txt")))
    else:
        open(sys.argv[2], "wb").write(run_list(open(sys.argv[1], "rb").read()))
