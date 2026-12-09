"""Reference of a search for moving objects in a stack of images (prototype). Integers only: every implementation
must return the same bytes for the same batch. The job is not in spec/sky-search.md and no server hands it out.

    python moving_ref.py BATCH RESULT     the result file of a batch file (the .npz of moving_batch.py)
    python moving_ref.py --check          the self-check

A batch is a stack of N images of H rows and W columns, already cleaned by the server (moving_batch.py):

    A   int16  [N, H, W]   signal over variance of each pixel, after the matched filter
    W   uint16 [N, H, W]   weight of each pixel, after the matched filter
    SH  int16  [N, V]      shift in pixels of image k for speed index i, the same table for rows and columns
    DMIN, VMIN2, V0        the integers of the acceptance rules

A path is a pair of speed indexes (i for rows, j for columns) and a pixel (y, x). Along it

    n = sum over k of A[k, y + SH[k, i], x + SH[k, j]]        0 outside the image
    d = the same sum over W
    q = (n * n * 1024) div d                                  0 when d is 0

The score of the path is q when n > 0, d >= DMIN and (i - V0)^2 + (j - V0)^2 >= VMIN2, and 0 otherwise. An object
too faint for one image adds up along its own path and nowhere else.

The result holds five int64 per pair (i, j), in the order i * V + j, little endian:

    the best score of the pair and its pixel y * W + x, the lowest pixel among ties
    three quartiles of the signed value t = q for n >= 0 and -q for n < 0, over the c pixels with d >= DMIN:
    entries c div 4, c div 2 and 3c div 4 of the sorted values, zeros when c is 0

The quartiles let the server say how far the best score of a pair stands above the others of that pair.
"""
import sys

import numpy as np

MAX_IMAGES = 2048  # keeps n * n * 1024 below 2^63
SCALE = 1024


def search(A, W, SH, dmin, vmin2, v0):
    """the result of a batch: int64 [V * V, 5]"""
    N, H, Wd = A.shape
    V = SH.shape[1]
    assert N <= MAX_IMAGES and W.shape == A.shape and SH.shape[0] == N
    m = int(np.abs(SH).max())
    pad = ((0, 0), (m, m), (m, m))
    Ap, Wp = np.pad(A.astype(np.int64), pad), np.pad(W.astype(np.int64), pad)
    rows, cols = np.arange(H) + m, np.arange(Wd) + m
    jj = np.arange(V)
    out = np.zeros((V * V, 5), np.int64)
    for i in range(V):
        n = np.zeros((V, H, Wd), np.int64)
        d = np.zeros_like(n)
        for k in range(N):
            r = rows + int(SH[k, i])
            c = cols[None, :] + SH[k].astype(np.int64)[:, None]  # [V, W]
            n += Ap[k][r][:, c].transpose(1, 0, 2)
            d += Wp[k][r][:, c].transpose(1, 0, 2)
        q = n * n * SCALE // np.maximum(d, 1)
        full = d >= dmin
        fast = ((i - v0) ** 2 + (jj - v0) ** 2 >= vmin2)[:, None, None]
        s = np.where((n > 0) & full & fast, q, 0).reshape(V, -1)
        out[i * V:(i + 1) * V, 0] = s.max(1)
        out[i * V:(i + 1) * V, 1] = s.argmax(1)  # argmax takes the first: the lowest pixel among ties
        t = np.where(n < 0, -q, q).reshape(V, -1)
        full = full.reshape(V, -1)
        for j in range(V):
            v = np.sort(t[j][full[j]])
            if v.size:
                out[i * V + j, 2:] = v[[v.size // 4, v.size // 2, 3 * v.size // 4]]
    return out


def slow_pair(A, W, SH, dmin, vmin2, v0, i, j):
    """one pair of speeds, one path at a time, in plain Python integers: what an audit runs"""
    N, H, Wd = A.shape
    best, first, signed = 0, 0, []
    for y in range(H):
        for x in range(Wd):
            n = d = 0
            for k in range(N):
                yy, xx = y + int(SH[k, i]), x + int(SH[k, j])
                if 0 <= yy < H and 0 <= xx < Wd:
                    n += int(A[k, yy, xx])
                    d += int(W[k, yy, xx])
            q = n * n * SCALE // d if d else 0
            if d >= dmin:
                signed.append(-q if n < 0 else q)
            if n > 0 and d >= dmin and (i - v0) ** 2 + (j - v0) ** 2 >= vmin2 and q > best:
                best, first = q, y * Wd + x
    signed.sort()
    c = len(signed)
    return [best, first] + ([signed[c // 4], signed[c // 2], signed[3 * c // 4]] if c else [0, 0, 0])


def run(path):
    """the bytes of the result of a batch file"""
    z = np.load(path)
    return search(z["A"], z["W"], z["SH"], int(z["DMIN"]), int(z["VMIN2"]), int(z["V0"])).astype("<i8").tobytes()


def check():
    rng = np.random.default_rng(7)
    N, H, Wd, V = 9, 7, 8, 5
    A = rng.integers(-300, 300, (N, H, Wd)).astype(np.int16)
    W = rng.integers(0, 200, (N, H, Wd)).astype(np.uint16)
    SH = np.rint(np.outer(np.arange(N) - N // 2, np.linspace(-1, 1, V))).astype(np.int16)
    args = (A, W, SH, int(np.median(W.astype(np.int64).sum(0)) // 2), 1, V // 2)
    got = search(*args)
    for p in range(V * V):
        assert got[p].tolist() == slow_pair(*args, p // V, p % V), p
    assert not got[(V // 2) * V + V // 2, 0], "the pair of speed zero has no score"
    assert got[:, 0].max() > 0 and (got[:, 2] <= got[:, 3]).all() and (got[:, 3] <= got[:, 4]).all()
    # an object on one path: +200 in every image along speeds (4, 0) from pixel (5, 6), flat weights
    H, Wd = 11, 12
    A = np.zeros((N, H, Wd), np.int16)
    W = np.full((N, H, Wd), 100, np.uint16)
    for k in range(N):
        A[k, 5 + SH[k, 4], 6 + SH[k, 0]] = 200
    got = search(A, W, SH, 1, 1, V // 2)
    p = int(got[:, 0].argmax())
    assert (p, int(got[p, 1])) == (4 * V + 0, 5 * Wd + 6) and got[p, 0] == (200 * N) ** 2 * SCALE // (100 * N)
    # nothing anywhere: every score is 0 and the tie goes to pixel 0
    assert not search(np.zeros_like(A), W, SH, 1, 1, V // 2)[:, :2].any()
    print("moving_ref: self-check ok")


if __name__ == "__main__":
    if sys.argv[1:] == ["--check"]:
        check()
    elif len(sys.argv) == 3:
        with open(sys.argv[2], "wb") as f:
            f.write(run(sys.argv[1]))
    else:
        sys.exit(__doc__)
