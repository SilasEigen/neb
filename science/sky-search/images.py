"""The sky search, version 3 (spec/sky-search.md sections 20 to 24): the miner makes the light curves itself, from
the full-frame images of TESS. A batch is a strip of rows of one camera CCD over a whole sector and the pixels of
the stars in it. The miner reads only those rows of each image, measures each star in a small aperture, then
prepares and searches the light curves as in version 2.

    python images.py BATCH RESULT        the result file of a strip batch, the images read from the archive
    python images.py --check             the self-check, without network

The photometry uses the 32-bit floats of the images widened to 64 bits, medians picked by rank and sums in a fixed
order, so two miners return the same bytes.
"""
import concurrent.futures as cf
import http.client
import re
import struct
import sys
import threading
import time
import urllib.parse

import numpy as np

import archive as A
import sky_ref as S

VERSION = 3
HOST = A.ARCHIVE.split("/")[2]
ROOT = "tess/public/ffi/"
MOST_STARS = 2048
MOST_ROWS = 64
APERTURE = 1  # the aperture is the 3 x 3 pixels around the star
RING = (3, 4)  # the background is the pixels at a Chebyshev distance of 3 or 4: 56 pixels
LEAST_RING = 28  # a background needs at least 28 of them with a finite value
HEAD = 23040  # bytes asked for the two headers at first; more when they are longer
STRIP = struct.Struct("<4sHHIHBBI32sHH")  # magic, version, zero, stars, sector, camera, CCD, images, hash, first row, rows


def keys_hash(keys):
    """BLAKE3 of the keys in their order, each followed by a newline"""
    return S.blake3(b"".join(k.encode() + b"\n" for k in keys))


def write_strip(sector, camera, ccd, keys, first, rows, stars):
    """a batch of version 3: the image keys of the sector and CCD (named by their count and hash), the rows of the
    strip, and (column, row, flipped) of each star"""
    head = STRIP.pack(S.BATCH_MAGIC, VERSION, 0, len(stars), sector, camera, ccd, len(keys), keys_hash(keys), first, rows)
    return head + b"".join(struct.pack("<BBHH", int(fl), 0, c, r) for c, r, fl in stars)


def read_strip(raw):
    """(sector, camera, CCD, image count, image hash, first row, rows, stars) of a batch of version 3; ValueError
    when the file breaks a rule of section 21"""
    if len(raw) < STRIP.size:
        raise ValueError("too short")
    magic, version, _, count, sector, camera, ccd, images, digest, first, rows = STRIP.unpack_from(raw)
    if magic != S.BATCH_MAGIC or version != VERSION or count > MOST_STARS or not 9 <= rows <= MOST_ROWS:
        raise ValueError("not a sky search batch of version %d" % VERSION)
    if not (1 <= camera <= 4 and 1 <= ccd <= 4) or len(raw) != STRIP.size + 6 * count:
        raise ValueError("bad strip")
    stars = []
    for i in range(count):
        flags, zero, c, r = struct.unpack_from("<BBHH", raw, STRIP.size + 6 * i)
        if flags > 1 or zero or not first + RING[1] <= r < first + rows - RING[1] or c < RING[1]:
            raise ValueError("bad star")
        stars.append((c, r, bool(flags)))
    return sector, camera, ccd, images, digest, first, rows, stars


class Archive:
    """the reads a miner makes from the public bucket: listings and byte ranges, over plain HTTP, one kept-alive
    connection per thread; a failed read is tried again a few times, then raises"""

    def __init__(self):
        self.local = threading.local()

    def get(self, path, headers=None):
        for attempt in range(6):
            try:
                if not hasattr(self.local, "c"):
                    self.local.c = http.client.HTTPConnection(HOST, 80, timeout=60)
                self.local.c.request("GET", path, headers={"user-agent": "neb-sky", **(headers or {})})
                r = self.local.c.getresponse()
                return r.status, r.read()
            except (OSError, http.client.HTTPException):
                self.local.__dict__.pop("c", None)
                time.sleep(1 + 2 * attempt)
        raise OSError("the archive does not answer: " + path)

    def range(self, key, a, b, short=False):
        """bytes `a` to `b` of a file; with `short`, a file that ends before `b` gives what it has"""
        for attempt in range(6):
            status, data = self.get("/" + key, {"Range": "bytes=%d-%d" % (a, b)})
            if status == 206 and (len(data) == b - a + 1 or (short and 0 < len(data) < b - a + 1)):
                return data
            time.sleep(1 + 2 * attempt)
        raise OSError("cannot read %s" % key)

    def list(self, prefix, dirs):
        """the folders (dirs) or the keys under `prefix`, every page"""
        out, token = [], None
        while True:
            q = {"list-type": "2", "prefix": prefix}
            if dirs:
                q["delimiter"] = "/"
            if token:
                q["continuation-token"] = token
            status, text = self.get("/?" + urllib.parse.urlencode(q))
            if status != 200:
                raise OSError("listing %s: HTTP %d" % (prefix, status))
            text = text.decode()
            out += re.findall(r"<Prefix>([^<]+)</Prefix>" if dirs else r"<Key>([^<]+)</Key>", text)
            m = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", text)
            if not m:
                return [x for x in out if x != prefix]
            token = m.group(1).replace("&amp;", "&")


def image_keys(archive, sector, camera, ccd):
    """the calibrated full-frame images of one CCD in a sector, sorted (section 21)"""
    root = "%ss%04d/" % (ROOT, sector)
    keys = []
    for year in archive.list(root, True):
        for day in archive.list(year, True):
            keys += [k for k in archive.list("%s%d-%d/" % (day, camera, ccd), False) if k.endswith("_ffic.fits")]
    return sorted(keys)


def headers(archive, key):
    """(mid time, quality, offset of the data, width, height) of one image, from its two headers (section 22)"""
    raw, want = b"", HEAD
    while True:
        raw = raw + archive.range(key, len(raw), want - 1, True)
        try:
            words, at = A.header(raw, 0)
            image, start = A.header(raw, at)
            break
        except ValueError:  # a header runs past what was read: read more
            if want >= 8 * HEAD or len(raw) < want:
                raise
            want *= 2
    if words.get("SIMPLE") is not True or words.get("NAXIS", 0) != 0 or image.get("XTENSION") != "IMAGE" or image.get("BITPIX") != -32:
        raise ValueError("not a calibrated full-frame image")
    numbers = [words.get("TSTART"), words.get("TSTOP"), image.get("DQUALITY"), image.get("NAXIS1"), image.get("NAXIS2")]
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in numbers) or not all(isinstance(v, int) for v in numbers[2:]):
        raise ValueError("not a calibrated full-frame image")
    return (float(numbers[0]) + float(numbers[1])) / 2.0, numbers[2], start, numbers[3], numbers[4]


def photometry(rows, c, r):
    """the flux of the star at column `c`, row `r` of the strip `rows` (64-bit floats), or None (section 23)"""
    box = rows[r - RING[1]:r + RING[1] + 1, c - RING[1]:c + RING[1] + 1]
    if box.shape != (2 * RING[1] + 1, 2 * RING[1] + 1):
        return None
    ring = [box[i, j] for i in range(box.shape[0]) for j in range(box.shape[1])
            if max(abs(i - RING[1]), abs(j - RING[1])) >= RING[0] and np.isfinite(box[i, j])]
    if len(ring) < LEAST_RING:
        return None
    ring.sort()
    h = len(ring) // 2
    bg = ring[h] if len(ring) % 2 else (ring[h - 1] + ring[h]) / 2.0
    total = 0.0
    for i in range(r - APERTURE, r + APERTURE + 1):
        for j in range(c - APERTURE, c + APERTURE + 1):
            v = rows[i, j]
            if not np.isfinite(v):
                return None
            total += v - bg
    return total


def run_strip(raw, archive=None, threads=8, only=None):
    """the result file of version 3 of a strip batch; with `only`, a list of star indices, the records of those stars
    alone (the light audit of the server: little memory and processor, the same download)"""
    archive = archive or Archive()
    sector, camera, ccd, count, digest, first, nrows, stars = read_strip(raw)
    picked = list(range(len(stars))) if only is None else list(only)
    keys = image_keys(archive, sector, camera, ccd)
    if len(keys) != count or keys_hash(keys) != digest:
        raise ValueError("the archive holds other images than the batch names")

    def one(key):
        t, quality, start, width, height = headers(archive, key)
        if quality != 0:
            return None
        if first + nrows > height or any(c + RING[1] >= width for c, _, _ in stars):
            raise ValueError("the strip does not fit the image")
        a = start + first * width * 4
        rows = np.frombuffer(archive.range(key, a, a + nrows * width * 4 - 1), ">f4").reshape(nrows, width).astype(np.float64)
        return t, [photometry(rows, stars[i][0], stars[i][1] - first) for i in picked]

    with cf.ThreadPoolExecutor(threads) as ex:
        measured = [m for m in ex.map(one, keys) if m is not None]
    out = []
    for k, i in enumerate(picked):
        flipped = stars[i][2]
        pts = [(t, f[k]) for t, f in measured if f[k] is not None]
        t = np.array([p[0] for p in pts], np.float64)
        f = np.array([p[1] for p in pts], np.float64)
        status, x, start, scale = A.curve(t, f)
        out.append(A.pack(status, (0, 0.0, 0.0, 0.0), x, start, scale, flipped))
    if only is not None:
        return out
    return struct.pack("<4sHH32sI", S.RESULT_MAGIC, VERSION, 0, S.blake3(raw), len(stars)) + b"".join(out)


def read_result(raw):
    """(batch hash, records) of a result of version 3: the records of version 2"""
    return A.read_result(raw, VERSION, MOST_STARS)


class Fake:
    """an archive in memory, for the self-check and the vectors: files by key"""

    def __init__(self, files):
        self.files = files

    def range(self, key, a, b, short=False):
        data = self.files[key]
        if a >= len(data) or (b >= len(data) and not short):
            raise OSError("past the end")
        return data[a:b + 1]

    def list(self, prefix, dirs):
        under = [k[len(prefix):] for k in self.files if k.startswith(prefix)]
        if dirs:
            return sorted({prefix + u.split("/")[0] + "/" for u in under if "/" in u})
        return sorted(prefix + u for u in under)


def card(text):
    return text.ljust(80)


def synthetic_image(seed, index, width, height, quality, stars):
    """a small full-frame image made from integers only, so the Rust tests make the same one: a level of 100 with
    noise from a linear congruential generator, and each star (column, row, peak, period, depth) a 3 x 3 spot that
    dims by `depth` during 4 of every `period` images. Image 7 has a pixel without value next to the first star."""
    def block(cards):
        text = "".join(card(c) for c in cards + ["END"])
        return (text + " " * (-len(text) % 2880)).encode()
    t0 = 3000.0 + index * (10 / 1440)
    head = block(["SIMPLE  =                    T", "BITPIX  =                    8", "NAXIS   =                    0",
                  "TSTART  = %r" % t0, "TSTOP   = %r" % (t0 + 10 / 1440)])
    head += block(["XTENSION= 'IMAGE   '", "BITPIX  =                  -32", "NAXIS   =                    2",
                   "NAXIS1  = %20d" % width, "NAXIS2  = %20d" % height, "DQUALITY= %20d" % quality])
    x, pix = seed * 1000003 + index, np.empty((height, width), np.float64)
    for r in range(height):
        for c in range(width):
            x = (x * 6364136223846793005 + 1442695040888963407) % 2 ** 64
            pix[r, c] = 100.0 + ((x >> 33) % 21 - 10) * 0.5
    for c, r, peak, period, depth in stars:
        level = peak * (1.0 - depth) if index % period < 4 else peak
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                pix[r + i, c + j] += level if (i, j) == (0, 0) else level * 0.25
    if index == 7:
        pix[stars[0][1] + 4, stars[0][0] + 4] = np.nan
    data = pix.astype(">f4").tobytes()
    return head + data + b"\0" * (-len(data) % 2880)


VECTOR_STARS = [(10, 9, 400.0, 389, 0.05), (25, 12, 300.0, 233, 0.08), (40, 10, 50.0, 300, 0.0)]


def vector_archive(n=2100):
    """the archive of the vectors: one sector, one CCD, `n` images over two days folders, image 100 flagged"""
    files = {}
    for i in range(n):
        day = 200 + i * 10 // 1440
        key = "%ss0090/2025/%03d/3-2/tess2025%03d%06d-s0090-3-2-0000-s_ffic.fits" % (ROOT, day, day, i)
        files[key] = synthetic_image(9, i, 52, 24, 1 if i == 100 else 0, VECTOR_STARS)
    return Fake(files)


def vector_batch(archive):
    keys = image_keys(archive, 90, 3, 2)
    return write_strip(90, 3, 2, keys, 4, 14, [(10, 9, False), (25, 12, False), (40, 10, False), (10, 9, True)])


def vectors(path):
    """writes vectors/sky-search-images.txt: the strip batch over the images of vector_archive, each record and the
    result file"""
    fake = vector_archive()
    raw = vector_batch(fake)
    result = run_strip(raw, fake, 1)
    _, recs = read_result(result)
    with open(path, "w", newline="\n") as f:
        f.write("neb-sky-search-images-vectors 1\n")
        for r in recs:
            f.write("record %d %d %s\n" % (r["status"], len(r["slots"]), S.blake3(r["bytes"]).hex()))
        f.write("batch %s %s\n" % (raw.hex(), S.blake3(result).hex()))
    return [(r["status"], len(r["slots"]), r["entries"][0][1] / S.UNIT / 24) for r in recs]


def check():
    fake = vector_archive(700)
    raw = vector_batch(fake)
    assert read_strip(raw)[7] == [(10, 9, False), (25, 12, False), (40, 10, False), (10, 9, True)]
    for bad in (raw + b"x", raw[:STRIP.size] + struct.pack("<BBHH", 0, 0, 10, 5) * 4):
        try:
            read_strip(bad)
            raise AssertionError("a bad strip was read")
        except ValueError:
            pass
    rows = np.full((9, 9), 2.0)
    rows[4, 4] = 10.0
    assert photometry(rows, 4, 4) == 8.0
    rows[0, 0:8] = np.nan
    rows[1:8, 0] = np.nan
    rows[8, 0:8] = np.nan
    rows[1:9, 8] = np.nan
    assert photometry(rows, 4, 4) is None  # fewer than 28 pixels of background left
    small = vector_archive(2100)
    raw = vector_batch(small)
    whole = [r["bytes"] for r in read_result(run_strip(raw, small, 1))[1]]
    assert run_strip(raw, small, 1, [3, 1]) == [whole[3], whole[1]], "a sample gives the records of the whole run"
    # a strip that waits while its sector fills is retired, and the newest sectors are left alone
    import os
    import tempfile

    import batch_server
    with tempfile.TemporaryDirectory() as d:
        con = batch_server.db(os.path.join(d, "sky.db"), True)
        con.execute("insert into batch (hash, raw, made, version) values ('a', ?, 0, 3)", (raw,))
        assert batch_server.retire_stale(con, small) == 0
        grown = Fake({**small.files, ROOT + "s0090/2025/299/3-2/tess2025299000000-s0090-3-2-0000-s_ffic.fits": b""})
        assert batch_server.retire_stale(con, grown) == 1 and batch_server.retire_stale(con, grown) == 0
        assert con.execute("select state from batch").fetchone() == ("retired",)
        assert batch_server.next_strip(con, None, small) is False and not con.execute("select 1 from state").fetchall(), "one sector only: none is settled"
        con.close()
    print("ok: strip batches, photometry, sample of stars, stale strips")


if __name__ == "__main__":
    if sys.argv[1:] == ["--check"]:
        check()
    elif sys.argv[1:] == ["--vectors"]:
        import os
        print(vectors(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "vectors", "sky-search-images.txt")))
    else:
        open(sys.argv[2], "wb").write(run_strip(open(sys.argv[1], "rb").read()))
