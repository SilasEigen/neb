"""Server side of version 4 of the sky search (spec/sky-search.md, section 28): the images are cleaned once, with
floating point, and leave as integers. Floats are used here and nowhere after, so every miner reads the same
integers (moving_ref.py).

    python moving_batch.py CUBE BATCH [--inject X,Y,VX,VY,FLUX] [--modes 10] [--vmax 6] [--vmin 1] [--step 0.05]
    python moving_batch.py --ingest DB CUBE [--name TEXT] [--tile 256] [--overlap 64] [the options above]
    python moving_batch.py --found DB               the strongest paths the miners of a server agreed on
    python moving_batch.py --rank BATCH RESULT [--step 0.05]     the same for one batch file and its result file
    python moving_batch.py --check                  the self-check

CUBE is an .npz with `cube` [T, H, W], the flux of a cutout of the TESS full-frame images, and `time` [T] in days.
Positions are in pixels at the middle time and speeds in pixels per day. `--inject` adds a simulated object to the
images before anything else: the test of the search is that such an object comes back at its position and speed.
`--ingest` cleans the cutout once, cuts it into tiles that overlap and puts one batch per tile in the database of
batch_server.py; `--name` says which cutout it is. An object near the edge of a tile leaves it, so the next tile
starts `--overlap` pixels before the end of this one.

moving_feed.py does the same without a file: it reads the images of a camera CCD from the archive, band of rows
after band, and keeps the queue of a server filled.

The steps:
1. the images are averaged into bins of three hours, short enough that the fastest path moves under one pixel
2. the strongest time patterns shared by all pixels are removed from the bins (`--modes`): the pointing jitter moves
   every star at once, a faint moving dot does not follow it
3. each pixel loses its median over the bins 1.5 to 3 days away: the stars and anything fixed
4. the noise of each pixel and each bin gives the weights, and values beyond 5 sigma are clipped
5. each bin goes through the matched filter of a point source. Filtering each bin and then adding along a path
   equals adding and then filtering, because both are sums, so the miner only adds.
"""
import argparse
import json
import math
import warnings

import numpy as np

import moving_ref as M

MOST_BYTES = 64 << 20  # the longest batch file a miner reads

PSF = 0.8  # pixels, a Gaussian in place of the TESS point spread function
BIN = 0.125  # days
NEAR, FAR = 1.5, 3.0  # days: the bins a pixel is compared with
CLIP = 5.0


def inject(cube, time, x0, y0, vx, vy, flux):
    """adds a point source of that flux on a straight path; (x0, y0) is its place at the middle time"""
    t0 = 0.5 * (time[0] + time[-1])
    yy, xx = np.mgrid[0:cube.shape[1], 0:cube.shape[2]]
    for k, t in enumerate(time):
        g = np.exp(-((xx - x0 - vx * (t - t0)) ** 2 + (yy - y0 - vy * (t - t0)) ** 2) / (2 * PSF**2))
        cube[k] += flux * g / (2 * math.pi * PSF**2)


def smooth(a, g):
    """each image of the stack filtered by the outer product of g with itself, zeros outside"""
    h = len(g) // 2
    for axis in (1, 2):
        p = np.pad(a, [(0, 0)] + [(h, h) if ax == axis else (0, 0) for ax in (1, 2)])
        a = sum(w * np.take(p, np.arange(s, s + a.shape[axis]), axis) for s, w in enumerate(g))
    return a


def bins(cube, time):
    """(mean image, mean time) of each bin of three hours that holds two images or more: step 1"""
    idx = np.floor((time - time[0]) / BIN).astype(int)
    keep = [k for k in np.unique(idx) if (idx == k).sum() >= 2]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # the mean of a pixel with no data
        return np.stack([np.nanmean(cube[idx == k], 0) for k in keep]), np.array([time[idx == k].mean() for k in keep])


def clean(b, bt, modes):
    """(signal over variance, weight, time of each bin) of the bins of a stack: steps 2 to 5"""
    N, H, Wd = b.shape
    b = b.astype(np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # medians and means of pixels with no data
        if modes:
            X = b.reshape(N, -1)
            gap = ~np.isfinite(X)
            X = X - np.nanmedian(X, 0)
            X[gap] = 0
            U = np.linalg.eigh(X @ X.T)[1][:, -modes:]  # the time patterns: the last eigenvectors are the strongest
            X -= U @ (U.T @ X)
            X[gap] = np.nan
            b = X.reshape(N, H, Wd)
        b -= np.nanmedian(b, axis=(1, 2), keepdims=True)
        r = np.empty_like(b)
        for k in range(len(bt)):
            gap = np.abs(bt - bt[k])
            r[k] = b[k] - np.nanmedian(b[(gap >= NEAR) & (gap <= FAR)], 0)
        r -= np.nanmedian(r, axis=(1, 2), keepdims=True)
        r -= np.nanmedian(r, axis=1, keepdims=True)  # what is left of the column structure
        ok = np.isfinite(r)
        per_pixel = np.maximum(1.4826 * np.nanmedian(np.abs(r), 0), 1e-6)
        per_bin = np.maximum(1.4826 * np.nanmedian(np.abs(r / per_pixel), axis=(1, 2)), 1e-6)
    sigma = per_pixel[None] * per_bin[:, None, None]
    z = np.clip(np.where(ok, r, 0) / sigma, -CLIP, CLIP)
    g = np.exp(-np.arange(-3, 4) ** 2 / (2 * PSF**2))
    return smooth(np.where(ok, z / sigma, 0), g), smooth(np.where(ok, 1 / sigma**2, 0), g**2), bt


def pack(num, den, bt, middle, vmax=6.0, vmin=1.0, step=0.05):
    """the batch file of a cleaned stack, or of a tile of one"""
    assert len(bt) <= M.MAX_IMAGES
    # one scale per stack: the 99.9th percentile fills the type and the rest is clipped. A field with a very wide
    # range of noise would need a scale per bin.
    A = np.clip(np.rint(num * (32767 / max(np.quantile(np.abs(num), 0.999), 1e-30))), -32767, 32767).astype(np.int16)
    W = np.clip(np.rint(den * (65535 / max(np.quantile(den, 0.999), 1e-30))), 0, 65535).astype(np.uint16)
    vs = np.arange(-vmax, vmax + 1e-9, step)
    raw = M.write_batch(
        A, W, np.rint(np.outer(bt - middle, vs)).astype(np.int16),
        int(np.median(W.astype(np.int64).sum(0)) // 2),  # a path keeps half the usual weight
        int(round((vmin / step) ** 2)),  # slower paths are left to the star subtraction
        len(vs) // 2)  # the index of speed zero
    assert len(raw) <= MOST_BYTES, "this batch is too long for a miner: cut smaller tiles"
    return raw


def make(cube, time, modes=10, **speeds):
    """the batch file of a whole cutout"""
    return pack(*clean(*bins(cube, time), modes), 0.5 * (time[0] + time[-1]), **speeds)


def tiles(shape, tile, overlap):
    """(first row, first column) of each tile of an image of that shape"""
    assert 0 <= overlap < tile <= M.MAX_SIDE
    step = tile - overlap
    return [(y, x) for y in range(0, max(shape[0] - overlap, 1), step) for x in range(0, max(shape[1] - overlap, 1), step)]


def ingest(db, cube, time, name, tile, overlap, modes, **speeds):
    """one batch of version 4 per tile of a cutout, in the database of a batch server"""
    import batch_server
    con = batch_server.db(db, True)
    num, den, bt = clean(*bins(cube, time), modes)
    rng = np.random.default_rng()
    for y, x in tiles(num.shape[1:], tile, overlap):
        raw = pack(num[:, y:y + tile, x:x + tile], den[:, y:y + tile, x:x + tile], bt, 0.5 * (time[0] + time[-1]), **speeds)
        batch_server.cut_moving(con, raw, {"name": name, "row": y, "column": x, "step": speeds["step"]}, rng)


def keep_found(con, top=8, most=4):
    """reads the strongest paths of a few agreed batches of version 4 into the record of each batch, in pixels of
    the CCD or the cutout, then drops the files of the batch and of its results: a stack is tens of megabytes and
    the paths are all that is read later. Returns how many batches it read."""
    rows = con.execute("""select b.hash, b.raw, (select r.raw from result r where r.batch = b.hash and r.hash = b.answer limit 1)
                          from batch b where b.version = 4 and b.state = 'agreed' and length(b.raw) > 0 limit ?""", (most,)).fetchall()
    for h, raw, body in rows:
        about = json.loads(con.execute("select value from state where key = ?", ("moving:" + h,)).fetchone()[0])
        about["found"] = [[round(sig, 2), vx, vy, x + about["column"], y + about["row"]] for sig, vx, vy, x, y in rank_file(raw, body, about["step"], top)]
        con.execute("insert or replace into state values (?, ?)", ("moving:" + h, json.dumps(about)))
        con.execute("update batch set raw = x'' where hash = ?", (h,))
        con.execute("update result set raw = x'' where batch = ?", (h,))
        con.commit()
    return len(rows)


def found(db, top):
    """prints the strongest paths the miners agreed on, the best first, in pixels of the CCD or the cutout"""
    import batch_server
    con = batch_server.db(db, True)
    while keep_found(con):
        pass
    paths = []
    for (value,) in con.execute("select value from state where key like 'moving:%'"):
        about = json.loads(value)
        paths += [(p, about["name"]) for p in about.get("found", [])]
    paths.sort(key=lambda p: -p[0][0])
    print("sigmas     vx     vy     x     y  field")
    for (sig, vx, vy, x, y), name in paths[:top]:
        print("%6.1f %6.2f %6.2f %5d %5d  %s" % (sig, vx, vy, x, y, name))
    print("%d agreed batch(es) of version 4" % con.execute("select count(*) from batch where version = 4 and state = 'agreed'").fetchone()[0])


def rank_file(raw, body, step, top=8):
    """the strongest paths of a batch file and its result file"""
    stack = M.read_batch(raw)
    named, res = M.read_result(body)
    assert named == M.S.blake3(raw), "not the result of this batch"
    return rank(res, (np.arange(stack[2].shape[1]) - stack[5]) * step, stack[0].shape[2], top)


def show(rows, x0=0, y0=0):
    print("sigmas     vx     vy     x     y")
    for sig, vx, vy, x, y in rows:
        print("%6.1f %6.2f %6.2f %5d %5d" % (sig, vx, vy, x + x0, y + y0))


def rank(res, vs, width, top=8):
    """the strongest paths of a result, best first: (sigmas above the median of its pair of speeds, vx, vy, x, y).
    Paths within 4 pixels and half a pixel per day of a stronger one are the same object and are left out."""
    root = np.sign(res[:, 2:5]) * np.sqrt(np.abs(res[:, 2:5]).astype(np.float64))
    spread = (root[:, 2] - root[:, 0]) / 1.349
    above = (np.sqrt(res[:, 0]) - root[:, 1]) / np.where(spread > 0, spread, 1)
    sig = np.where((spread > 0) & (res[:, 0] > 0), above, 0)
    out = []
    for p in np.argsort(-sig, kind="stable"):
        if len(out) == top or sig[p] <= 0:
            break
        i, j = divmod(int(p), len(vs))
        y, x = divmod(int(res[p, 1]), width)
        if all(math.hypot(x - o[3], y - o[4]) > 4 or math.hypot(vs[j] - o[1], vs[i] - o[2]) > 0.5 for o in out):
            out.append((float(sig[p]), float(vs[j]), float(vs[i]), x, y))
    return out


def check():
    rng = np.random.default_rng(3)
    time = np.arange(0, 12, 0.05)
    H, Wd = 24, 32
    yy, xx = np.mgrid[0:H, 0:Wd]
    spots = rng.uniform((0, 0, 50), (Wd, H, 500), (12, 3))
    stars = sum(f * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / 2) for x, y, f in spots)
    jitter = 1 + 0.02 * np.sin(time * 7)[:, None, None]  # every star at once
    cube = stars[None] * jitter + rng.normal(0, 1, (len(time), H, Wd))
    inject(cube, time, 16, 12, 1.0, -0.5, 8.0)
    raw = make(cube, time, modes=3, vmax=2.0, vmin=0.5, step=0.25)
    sig, vx, vy, x, y = rank_file(raw, M.run(raw), 0.25)[0]
    assert (vx, vy) == (1.0, -0.5) and abs(x - 16) <= 1 and abs(y - 12) <= 1 and sig > 6, (sig, vx, vy, x, y)
    assert tiles((24, 32), 16, 4) == [(0, 0), (0, 12), (0, 24), (12, 0), (12, 12), (12, 24)] and tiles((5, 5), 8, 2) == [(0, 0)]
    flat = np.arange(49.0).reshape(1, 7, 7)
    assert np.allclose(smooth(flat, np.array([0, 1, 0])), flat) and smooth(np.ones((1, 7, 7)), np.ones(3))[0, 3, 3] == 9
    print("moving_batch: self-check ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("files", nargs="*")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--rank", action="store_true")
    ap.add_argument("--ingest", metavar="DB")
    ap.add_argument("--found", metavar="DB")
    ap.add_argument("--name", default="")
    ap.add_argument("--tile", type=int, default=256)
    ap.add_argument("--overlap", type=int, default=64)
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--inject", action="append", default=[])
    ap.add_argument("--modes", type=int, default=10)
    ap.add_argument("--vmax", type=float, default=6.0)
    ap.add_argument("--vmin", type=float, default=1.0)
    ap.add_argument("--step", type=float, default=0.05)
    a = ap.parse_args()
    speeds = dict(vmax=a.vmax, vmin=a.vmin, step=a.step)
    if a.check:
        check()
    elif a.found:
        found(a.found, a.top)
    elif a.rank and len(a.files) == 2:
        with open(a.files[0], "rb") as f, open(a.files[1], "rb") as g:
            show(rank_file(f.read(), g.read(), a.step, min(a.top, 8)))
    elif len(a.files) == 1 + (not a.ingest):
        z = np.load(a.files[0])
        cube, time = z["cube"].astype(np.float64), z["time"]
        for spec in a.inject:
            inject(cube, time, *map(float, spec.split(",")))
        if a.ingest:
            ingest(a.ingest, cube, time, a.name or "cutout", a.tile, a.overlap, a.modes, **speeds)
        else:
            raw = make(cube, time, a.modes, **speeds)
            with open(a.files[1], "wb") as f:
                f.write(raw)
            print("%d bins of %d x %d pixels, %.1f MB" % (*M.read_batch(raw)[0].shape, len(raw) / 1e6))
    else:
        ap.error("see the usage lines at the top of the file")
