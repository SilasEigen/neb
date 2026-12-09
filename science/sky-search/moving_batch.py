"""Server side of the search for moving objects (prototype): the images are cleaned once, with floating point, and
leave as integers. Floats are used here and nowhere after, so every miner reads the same integers (moving_ref.py).

    python moving_batch.py CUBE BATCH [--inject X,Y,VX,VY,FLUX] [--modes 10] [--vmax 6] [--vmin 1] [--step 0.05]
    python moving_batch.py --rank BATCH RESULT      the strongest paths of a result, as the server reads it
    python moving_batch.py --check                  the self-check

CUBE is an .npz with `cube` [T, H, W], the flux of a cutout of the TESS full-frame images, and `time` [T] in days.
Positions are in pixels at the middle time and speeds in pixels per day. `--inject` adds a simulated object to the
images before anything else: the test of the search is that such an object comes back at its position and speed.

The steps:
1. the strongest time patterns shared by all pixels are removed (`--modes`): the pointing jitter moves every star
   at once, a faint moving dot does not follow it
2. the images are averaged into bins of three hours, short enough that the fastest path moves under one pixel
3. each pixel loses its median over the bins 1.5 to 3 days away: the stars and anything fixed
4. the noise of each pixel and each bin gives the weights, and values beyond 5 sigma are clipped
5. each bin goes through the matched filter of a point source. Filtering each bin and then adding along a path
   equals adding and then filtering, because both are sums, so the miner only adds.
"""
import argparse
import math
import warnings

import numpy as np

import moving_ref as M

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


def clean(cube, time, modes):
    """(signal over variance, weight, time of each bin): steps 1 to 5"""
    T, H, Wd = cube.shape
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # medians and means of pixels with no data
        if modes:
            X = cube.reshape(T, -1).astype(np.float64)
            gap = ~np.isfinite(X)
            X = X - np.nanmedian(X, 0)
            X[gap] = 0
            U = np.linalg.svd(X, full_matrices=False)[0][:, :modes]
            X -= U @ (U.T @ X)
            X[gap] = np.nan
            cube = X.reshape(T, H, Wd)
        idx = np.floor((time - time[0]) / BIN).astype(int)
        keep = [k for k in np.unique(idx) if (idx == k).sum() >= 2]
        bt = np.array([time[idx == k].mean() for k in keep])
        b = np.stack([np.nanmean(cube[idx == k], 0) for k in keep])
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


def make(cube, time, modes=10, vmax=6.0, vmin=1.0, step=0.05):
    """the arrays of a batch, as moving_ref.py reads them"""
    num, den, bt = clean(cube, time, modes)
    assert len(bt) <= M.MAX_IMAGES
    # one scale per stack: the 99.9th percentile fills the type and the rest is clipped. A field with a very wide
    # range of noise would need a scale per bin.
    A = np.clip(np.rint(num * (32767 / np.quantile(np.abs(num), 0.999))), -32767, 32767).astype(np.int16)
    W = np.clip(np.rint(den * (65535 / np.quantile(den, 0.999))), 0, 65535).astype(np.uint16)
    vs = np.arange(-vmax, vmax + 1e-9, step)
    return dict(
        A=A, W=W, vs=vs,
        SH=np.rint(np.outer(bt - 0.5 * (time[0] + time[-1]), vs)).astype(np.int16),
        V0=len(vs) // 2,  # the index of speed zero
        VMIN2=int(round((vmin / step) ** 2)),  # slower paths are left to the star subtraction
        DMIN=int(np.median(W.astype(np.int64).sum(0)) // 2),  # a path keeps half the usual weight
    )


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
    b = make(cube, time, modes=3, vmax=2, vmin=0.5, step=0.25)
    res = M.search(b["A"], b["W"], b["SH"], b["DMIN"], b["VMIN2"], b["V0"])
    sig, vx, vy, x, y = rank(res, b["vs"], Wd)[0]
    assert (vx, vy) == (1.0, -0.5) and abs(x - 16) <= 1 and abs(y - 12) <= 1 and sig > 6, (sig, vx, vy, x, y)
    flat = np.arange(49.0).reshape(1, 7, 7)
    assert np.allclose(smooth(flat, np.array([0, 1, 0])), flat) and smooth(np.ones((1, 7, 7)), np.ones(3))[0, 3, 3] == 9
    print("moving_batch: self-check ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("files", nargs="*")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--rank", action="store_true")
    ap.add_argument("--inject", action="append", default=[])
    ap.add_argument("--modes", type=int, default=10)
    ap.add_argument("--vmax", type=float, default=6.0)
    ap.add_argument("--vmin", type=float, default=1.0)
    ap.add_argument("--step", type=float, default=0.05)
    a = ap.parse_args()
    if a.check:
        check()
    elif a.rank and len(a.files) == 2:
        z = np.load(a.files[0])
        res = np.fromfile(a.files[1], "<i8").reshape(-1, 5)
        print("sigmas     vx     vy     x     y")
        for row in rank(res, z["vs"], z["A"].shape[2]):
            print("%6.1f %6.2f %6.2f %5d %5d" % row)
    elif len(a.files) == 2:
        z = np.load(a.files[0])
        cube, time = z["cube"].astype(np.float64), z["time"]
        for spec in a.inject:
            inject(cube, time, *map(float, spec.split(",")))
        b = make(cube, time, a.modes, a.vmax, a.vmin, a.step)
        np.savez(a.files[1], **b)
        print("%d bins of %d x %d pixels, %d speeds per axis, %.1f MB of integers" % (
            *b["A"].shape, len(b["vs"]), (b["A"].nbytes + b["W"].nbytes) / 1e6))
    else:
        ap.error("see the usage lines at the top of the file")
