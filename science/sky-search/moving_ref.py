"""Reference of version 4 of the sky search (spec/sky-search.md, sections 25 to 28): a search for moving objects in
a stack of images. Integers only: every implementation returns the same bytes for the same batch.

    python moving_ref.py BATCH RESULT     the result file of a batch file
    python moving_ref.py --check          the self-check, with vectors/sky-search-moving.txt
    python moving_ref.py --vectors FILE   writes that vector file

A batch is a stack of N images of H rows and W columns, already cleaned by the server (moving_batch.py):

    SH  int16  [N, V]      shift in pixels of image k for speed index i, the same table for rows and columns
    A   int16  [N, H, W]   signal over variance of each pixel, after the matched filter
    W   uint16 [N, H, W]   weight of each pixel, after the matched filter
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
import os
import struct
import sys

import numpy as np

import sky_ref as S

VERSION = 4
MAX_IMAGES = 2048  # keeps n * n * 1024 below 2^63
MAX_SIDE = 512
MAX_SPEEDS = 255
SCALE = 1024
HEAD = struct.Struct("<4sHHHHHHHHII4x")  # magic, version, zero, N, H, W, V, V0, zero, VMIN2, DMIN, four zero bytes
VECTORS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "vectors", "sky-search-moving.txt")


def write_batch(A, W, SH, dmin, vmin2, v0):
    """the batch file of these arrays"""
    N, H, Wd = A.shape
    assert W.shape == A.shape and SH.shape[0] == N and 1 <= N <= MAX_IMAGES and max(H, Wd) <= MAX_SIDE
    assert 0 <= v0 < SH.shape[1] <= MAX_SPEEDS and 0 <= dmin < 2**32 and 0 <= vmin2 < 2**32
    head = HEAD.pack(S.BATCH_MAGIC, VERSION, 0, N, H, Wd, SH.shape[1], v0, 0, vmin2, dmin)
    return head + SH.astype("<i2").tobytes() + A.astype("<i2").tobytes() + W.astype("<u2").tobytes()


def read_batch(raw):
    """(A, W, SH, DMIN, VMIN2, V0) of a batch file; ValueError when it is not one"""
    if len(raw) < HEAD.size:
        raise ValueError("not a batch of version 4")
    magic, version, z1, N, H, Wd, V, v0, z2, vmin2, dmin = HEAD.unpack_from(raw)
    if magic != S.BATCH_MAGIC or version != VERSION or z1 or z2 or raw[28:32] != bytes(4):
        raise ValueError("not a batch of version 4")
    if not (1 <= N <= MAX_IMAGES and 1 <= H <= MAX_SIDE and 1 <= Wd <= MAX_SIDE and 1 <= V <= MAX_SPEEDS and v0 < V):
        raise ValueError("a size out of range")
    if len(raw) != HEAD.size + 2 * N * V + 4 * N * H * Wd:
        raise ValueError("wrong length")
    at = HEAD.size
    SH = np.frombuffer(raw, "<i2", N * V, at).reshape(N, V)
    A = np.frombuffer(raw, "<i2", N * H * Wd, at + 2 * N * V).reshape(N, H, Wd)
    W = np.frombuffer(raw, "<u2", N * H * Wd, at + 2 * N * V + 2 * N * H * Wd).reshape(N, H, Wd)
    return A, W, SH, dmin, vmin2, v0


def search(A, W, SH, dmin, vmin2, v0):
    """the entries of a batch: int64 [V * V, 5]"""
    N, H, Wd = A.shape
    V = SH.shape[1]
    m = int(np.abs(SH.astype(np.int64)).max())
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
        q = np.where(d > 0, n * n * SCALE // np.maximum(d, 1), 0)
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


def sums(A, W, SH, i, j):
    """(n, d) of every pixel for one pair of speeds: int64 [H, W] each"""
    N, H, Wd = A.shape
    n, d = np.zeros((H, Wd), np.int64), np.zeros((H, Wd), np.int64)
    for k in range(N):
        dy, dx = int(SH[k, i]), int(SH[k, j])
        y0, y1, x0, x1 = max(0, -dy), min(H, H - dy), max(0, -dx), min(Wd, Wd - dx)
        if y0 < y1 and x0 < x1:
            n[y0:y1, x0:x1] += A[k, y0 + dy:y1 + dy, x0 + dx:x1 + dx]
            d[y0:y1, x0:x1] += W[k, y0 + dy:y1 + dy, x0 + dx:x1 + dx]
    return n, d


def pair(A, W, SH, dmin, vmin2, v0, i, j):
    """the five integers of one pair of speeds: what the server computes itself for a few pairs of each batch"""
    n, d = sums(A, W, SH, i, j)
    q = np.where(d > 0, n * n * SCALE // np.maximum(d, 1), 0)
    full = d >= dmin
    s = np.where((n > 0) & full, q, 0).ravel() if (i - v0) ** 2 + (j - v0) ** 2 >= vmin2 else np.zeros(n.size, np.int64)
    v = np.sort(np.where(n < 0, -q, q)[full])
    c = v.size
    return [int(s.max()), int(s.argmax())] + ([int(v[c // 4]), int(v[c // 2]), int(v[3 * c // 4])] if c else [0, 0, 0])


def path_score(A, W, SH, dmin, vmin2, v0, i, j, pixel):
    """the score of one path in plain Python integers: what the server checks on the best pixel a result names"""
    N, H, Wd = A.shape
    y, x = divmod(pixel, Wd)
    n = d = 0
    for k in range(N):
        yy, xx = y + int(SH[k, i]), x + int(SH[k, j])
        if 0 <= yy < H and 0 <= xx < Wd:
            n += int(A[k, yy, xx])
            d += int(W[k, yy, xx])
    return n * n * SCALE // d if n > 0 and d >= max(dmin, 1) and (i - v0) ** 2 + (j - v0) ** 2 >= vmin2 else 0


def slow_pair(A, W, SH, dmin, vmin2, v0, i, j):
    """one pair of speeds, one path at a time, in plain Python integers: the check of the two functions above"""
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


def write_result(raw, entries):
    """the result file of a batch file and its entries"""
    return struct.pack("<4sHH32sI", S.RESULT_MAGIC, VERSION, 0, S.blake3(raw), len(entries)) + entries.astype("<i8").tobytes()


def read_result(body):
    """(hash of the batch, entries int64 [pairs, 5]) of a result file; ValueError when it is not one"""
    if len(body) < 44:
        raise ValueError("not a result of version 4")
    magic, version, zero, named, count = struct.unpack_from("<4sHH32sI", body)
    if magic != S.RESULT_MAGIC or version != VERSION or zero or len(body) != 44 + 40 * count:
        raise ValueError("not a result of version 4")
    return named, np.frombuffer(body, "<i8", 5 * count, 44).reshape(count, 5)


def run(raw):
    """the result file of a batch file"""
    return write_result(raw, search(*read_batch(raw)))


def vector_batches():
    """three small batches: noise with shifts that leave the image, an object on one path over flat weights, and
    values at both ends of their types with one speed and one pixel without weight"""
    rng = np.random.default_rng(7)
    N, H, Wd, V = 9, 7, 8, 5
    SH = np.rint(np.outer(np.arange(N) - N // 2, np.linspace(-1, 1, V))).astype(np.int16)
    A = rng.integers(-300, 300, (N, H, Wd)).astype(np.int16)
    W = rng.integers(0, 200, (N, H, Wd)).astype(np.uint16)
    noise = write_batch(A, W, 3 * SH, int(np.median(W.astype(np.int64).sum(0)) // 2), 1, V // 2)
    A = np.zeros((N, 11, 12), np.int16)
    for k in range(N):
        A[k, 5 + SH[k, 4], 6 + SH[k, 0]] = 200
    planted = write_batch(A, np.full(A.shape, 100, np.uint16), SH, 1, 1, V // 2)
    A = np.full((4, 3, 3), 32767, np.int16)
    A[:, 1] = -32768
    W = np.full(A.shape, 65535, np.uint16)
    W[:, 0, 0] = 0  # a path without weight: its q is 0
    ends = write_batch(A, W, np.zeros((4, 1), np.int16), 0, 0, 0)
    return noise, planted, ends


def vectors(path):
    with open(path, "w", newline="\n") as f:
        f.write("neb-sky-search-moving-vectors 1\n")
        for raw in vector_batches():
            f.write("batch %s %s %s\n" % (raw.hex(), run(raw)[44:].hex(), S.blake3(run(raw)).hex()))


def check():
    with open(VECTORS) as f:
        lines = f.read().split("\n")
    assert lines[0] == "neb-sky-search-moving-vectors 1" and len(lines) == 5, "the vector file"
    for line, raw in zip(lines[1:], vector_batches()):
        word, batch, entries, name = line.split(" ")
        assert word == "batch" and bytes.fromhex(batch) == raw, "the vector file is not the one --vectors writes"
        args = read_batch(raw)
        got = read_result(run(raw))[1]
        assert got.tobytes() == bytes.fromhex(entries) and S.blake3(run(raw)).hex() == name
        V = args[2].shape[1]
        for p in range(V * V):
            slow = slow_pair(*args, p // V, p % V)
            assert got[p].tolist() == slow == pair(*args, p // V, p % V), p
            assert path_score(*args, p // V, p % V, slow[1]) == slow[0]
        assert (got[:, 2] <= got[:, 3]).all() and (got[:, 3] <= got[:, 4]).all()
    noise, planted, ends = (read_result(run(raw))[1] for raw in vector_batches())
    assert not noise[12, 0] and noise[:, 0].max() > 0, "the pair of speed zero has no score"
    p = int(planted[:, 0].argmax())
    assert (p, int(planted[p, 1])) == (4 * 5 + 0, 5 * 12 + 6) and planted[p, 0] == (200 * 9) ** 2 * SCALE // (100 * 9)
    high, low = ((4 * v) ** 2 * SCALE // (4 * 65535) for v in (32767, 32768))
    assert ends.tolist() == [[high, 1, -low, high, high]]
    raw = vector_batches()[0]
    for bad in (b"", raw[:-1], raw + bytes(1), b"NEBS" + bytes([1]) + raw[5:], raw[:8] + bytes(2) + raw[10:]):
        try:
            read_batch(bad)
            raise AssertionError("a bad batch was read")
        except ValueError:
            pass
    print("moving_ref: self-check ok")


if __name__ == "__main__":
    if sys.argv[1:] == ["--check"]:
        check()
    elif len(sys.argv) == 3 and sys.argv[1] == "--vectors":
        vectors(sys.argv[2])
    elif len(sys.argv) == 3:
        with open(sys.argv[1], "rb") as f:
            raw = f.read()
        with open(sys.argv[2], "wb") as f:
            f.write(run(raw))
    else:
        sys.exit(__doc__)
