"""The sky search, version 2 (spec/sky-search.md sections 14 to 19): the batch names light curve files of the public
archive, and the miner reads them. It downloads each file, turns it into hourly integers the way the server of
version 1 does (prepare.py), runs the search of version 1 on them, and returns the integers with the entries.

    python archive.py BATCH RESULT        the result file of a list batch, the files read from the archive
    python archive.py --check             the self-check, without network

Every step after the download is defined to the bit: the integers come from a fixed order of floating point
operations that every language does the same way (sums, products, quotients and comparisons of 64-bit floats,
medians picked by rank), so two miners return the same file.
"""
import collections
import os
import re
import struct
import sys
import urllib.error
import urllib.request

import numpy as np

import sky_ref as S
from prepare import slots

ARCHIVE = "http://stpubdata.s3.amazonaws.com/"  # the public bucket of MAST; plain HTTP is enough, the server checks every result
PREFIX = "mast/hlsp/tglc/"
KEY = re.compile(r"mast/hlsp/tglc/s[0-9]{4}/[A-Za-z0-9_./-]{1,200}\.fits")  # with fullmatch, and no ".."
LIST_VERSION = 2
FAINT = 13.5  # TESS magnitude; the Quick-Look Pipeline covers the brighter stars
FLIPPED = 1  # flag of an item: search the light curve with its flux flipped
MOST_ITEMS = 256

# status of a light curve in a result of version 2
SEARCHED, NOT_FAINT, TOO_FEW, UNUSABLE, UNREADABLE, MISSING = range(6)
HEAD = struct.Struct("<BBHQddddd")  # status, zero, slots, TIC, RA, Dec, TESS magnitude, time of slot 0, scale


# a job of this family: the version of its files, what turns a light curve into slots, and the grid of its search.
# Version 2 looks for dips in hourly slots; version 5 (pulse.py) for short brightenings in slots of ten minutes
Job = collections.namedtuple("Job", "version slots grid")
DIPS = Job(LIST_VERSION, slots, S.DIP_GRID)


def write_list(items, version=LIST_VERSION):
    """a batch of version 2 (or 5, the same file) from (key, flipped) pairs"""
    out = [struct.pack("<4sHHI", S.BATCH_MAGIC, version, 0, len(items))]
    for key, flipped in items:
        k = key.encode()
        assert KEY.fullmatch(key) and ".." not in key, key
        out.append(struct.pack("<BBH", FLIPPED if flipped else 0, 0, len(k)) + k)
    return b"".join(out)


def read_list(raw, list_version=LIST_VERSION):
    """(key, flipped) of each item of a batch of version 2; ValueError when the file breaks a rule of section 15"""
    try:
        magic, version, _, count = struct.unpack_from("<4sHHI", raw)
    except struct.error:
        raise ValueError("too short") from None
    if magic != S.BATCH_MAGIC or version != list_version or count > MOST_ITEMS:
        raise ValueError("not a sky search batch of version %d" % list_version)
    items, at = [], 12
    for _ in range(count):
        if at + 4 > len(raw):
            raise ValueError("bad item")
        flags, _, n = struct.unpack_from("<BBH", raw, at)
        key = raw[at + 4:at + 4 + n].decode("ascii", "replace")
        if flags > FLIPPED or at + 4 + n > len(raw) or not KEY.fullmatch(key) or ".." in key:
            raise ValueError("bad item")
        items.append((key, bool(flags)))
        at += 4 + n
    if at != len(raw):
        raise ValueError("bytes after the last item")
    return items


def header(raw, at):
    """(keywords, offset after the END card) of one FITS header at `at`"""
    words = {}
    while True:
        if at + 2880 > len(raw):
            raise ValueError("header runs past the end of the file")
        block, at = raw[at:at + 2880], at + 2880
        for i in range(0, 2880, 80):
            card = block[i:i + 80].decode("ascii", "replace")
            key = card[:8].strip()
            if key == "END":
                return words, at
            if card[8:10] == "= ":
                words.setdefault(key, value(card[10:]))


def value(text):
    """the value of a card: a string, a number or a logical, the comment dropped"""
    text = text.strip()
    if text.startswith("'"):
        out, i = "", 1
        while i < len(text):
            if text[i] == "'":
                if text[i + 1:i + 2] != "'":
                    break
                i += 1
            out += text[i]
            i += 1
        return out.rstrip()
    text = text.split("/", 1)[0].strip()
    if text in ("T", "F"):
        return text == "T"
    if "_" in text:  # Python reads 1_000 as a number; the job does not
        return text
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text.replace("D", "E"))
    except ValueError:
        return text  # a value the job never reads, such as a complex number


WIDTH = {"L": 1, "B": 1, "I": 2, "J": 4, "K": 8, "E": 4, "D": 8, "A": 1}
TYPE = {"I": ">i2", "J": ">i4", "K": ">i8", "E": ">f4", "D": ">f8"}


def read_fits(raw):
    """(primary keywords, columns by name) of a light curve file: the first binary table after the primary header"""
    primary, at = header(raw, 0)
    if primary.get("SIMPLE") is not True:
        raise ValueError("not a FITS file")
    axes = [primary.get("NAXIS%d" % i, 0) for i in range(1, primary.get("NAXIS", 0) + 1)]
    size = abs(primary.get("BITPIX", 8)) // 8 * int(np.prod(axes)) if axes else 0
    at += -(-size // 2880) * 2880
    table, at = header(raw, at)
    if table.get("XTENSION") != "BINTABLE":
        raise ValueError("no binary table")
    width, rows = table["NAXIS1"], table["NAXIS2"]
    if at + width * rows > len(raw):
        raise ValueError("table runs past the end of the file")
    data, columns, offset = raw[at:at + width * rows], {}, 0
    for i in range(1, table["TFIELDS"] + 1):
        form = re.fullmatch(r"([0-9]*)([A-Z])", table["TFORM%d" % i].strip())
        if not form or form.group(2) not in WIDTH:
            raise ValueError("column format %s" % table["TFORM%d" % i])
        repeat, code = int(form.group(1) or 1), form.group(2)
        name = table.get("TTYPE%d" % i, "").strip()
        if repeat == 1 and code in TYPE and name not in columns:
            columns[name] = np.ndarray(rows, TYPE[code], data, offset, (width,))
        offset += repeat * WIDTH[code]
    if offset != width:
        raise ValueError("columns do not fill a row")
    return primary, columns


def star(raw, job=DIPS):
    """(status, (TIC, RA, Dec, TESS magnitude), slots, time of slot 0, scale) of one light curve file, section 16"""
    try:
        words, cols = read_fits(raw)
        tic = int(str(words["TICID"]).strip().replace("_", "?"))
        if not 0 <= tic < 2 ** 64 or any(isinstance(words[k], bool) for k in ("RA_OBJ", "DEC_OBJ", "TESSMAG")):
            raise ValueError("TIC or position")
        ra, dec, tmag = (float(str(words[k]).replace("_", "?")) for k in ("RA_OBJ", "DEC_OBJ", "TESSMAG"))
        t, f, a, b = (cols[k] for k in ("time", "cal_aper_flux", "TESS_flags", "TGLC_flags"))
    except (ValueError, KeyError, TypeError, struct.error):
        return UNREADABLE, (0, 0.0, 0.0, 0.0), None, 0.0, 0.0
    meta = (tic, ra, dec, tmag)
    if not tmag > FAINT:
        return NOT_FAINT, meta, np.zeros(0, np.int8), 0.0, 0.0
    t, f = t.astype(np.float64), f.astype(np.float64)
    keep = (a == 0) & (b == 0)
    status, x, start, scale = curve(t[keep], f[keep], job)
    return status, meta, x, start, scale


def curve(t, f, job=DIPS):
    """(status, slots, time of slot 0, scale) of a light curve, from section 16 step 3 on: the rows with a finite time
    and a finite flux above 0, in their order"""
    empty = np.zeros(0, np.int8)
    ok = np.isfinite(t) & np.isfinite(f) & (f > 0)
    t, f = t[ok], f[ok]
    # about 14 days of data: 2,000 points every 10 minutes (sectors 27 and later), 660 every 30 minutes before
    if len(t) < (2000 if len(t) < 2 or np.median(np.diff(t)) < 0.0125 else 660):
        return TOO_FEW, empty, 0.0, 0.0
    w = 1.0 / np.median(np.diff(t))  # samples in a day: the window of the trend
    if (t < t[0]).any() or not np.isfinite(w) or w >= 9e15:  # hours count from the first time; a window must fit in memory
        return UNUSABLE, empty, 0.0, 0.0
    try:
        x, start, scale = job.slots(t, f / np.median(f))
    except (ValueError, OverflowError):  # no slot left after cleaning, or more slots than the grid takes
        return UNUSABLE, empty, 0.0, 0.0
    return SEARCHED, x, start, scale


def flip(x):
    """the light curve with the flux flipped; no data stays no data"""
    return np.where(x == S.NO_DATA, S.NO_DATA, -x.astype(np.int16)).astype(np.int8)


def record(raw, flipped, job=DIPS):
    """the bytes of one light curve in a result of version 2; `raw` is the file, or None when the archive does not
    have it"""
    if raw is None:
        status, meta, x, start, scale = MISSING, (0, 0.0, 0.0, 0.0), None, 0.0, 0.0
    else:
        status, meta, x, start, scale = star(raw, job)
    return pack(status, meta, x, start, scale, flipped, job.grid)


def pack(status, meta, x, start, scale, flipped, grid=S.DIP_GRID):
    """the bytes of one record (section 18): the slots flipped when asked, and searched when the status is 0"""
    x = np.zeros(0, np.int8) if x is None else (flip(x) if flipped else x)
    entries = S.search(x, grid) if status == SEARCHED else np.zeros((S.KEEP, 4), np.int64)
    return (HEAD.pack(status, 0, len(x), *meta, start, scale) + x.tobytes()
            + b"".join(struct.pack("<QIHBB", int(s), int(p), int(a), int(q), 0) for s, p, a, q in entries))


def fetch(key):
    """the file of `key` from the archive, None when the archive answers 404; other failures raise"""
    try:
        with urllib.request.urlopen(urllib.request.Request(ARCHIVE + key, headers={"user-agent": "neb-sky"}), timeout=90) as r:
            return r.read()
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise


def run_list(raw, get=fetch, job=DIPS):
    """the result file of version 2 of a list batch"""
    items = read_list(raw, job.version)
    body = b"".join(record(get(key), flipped, job) for key, flipped in items)
    return struct.pack("<4sHH32sI", S.RESULT_MAGIC, job.version, 0, S.blake3(raw), len(items)) + body


def read_result(raw, version=LIST_VERSION, most=MOST_ITEMS, max_slots=S.MAX_SLOTS):
    """(batch hash, records) of a result of version 2 (or 3 or 5, the same records); each record is a dict with the
    slots and the entries"""
    magic, got, _, batch, count = struct.unpack_from("<4sHH32sI", raw)
    if magic != S.RESULT_MAGIC or got != version or count > most:
        raise ValueError("not a sky search result of version %d" % version)
    out, at = [], 44
    for _ in range(count):
        status, zero, n, tic, ra, dec, tmag, start, scale = HEAD.unpack_from(raw, at)
        if status > MISSING or zero or n > max_slots or (status != SEARCHED and n):
            raise ValueError("bad record")
        x = np.frombuffer(raw, np.int8, n, at + HEAD.size)
        e = at + HEAD.size + n
        if e + S.KEEP * 16 > len(raw):
            raise ValueError("record runs past the end of the file")
        entries = [struct.unpack_from("<QIHBB", raw, e + 16 * k)[:4] for k in range(S.KEEP)]
        out.append({"status": status, "tic": tic, "ra": ra, "dec": dec, "tmag": tmag, "start": start, "scale": scale, "slots": x,
                    "entries": entries, "bytes": raw[at:e + S.KEEP * 16]})
        at = e + S.KEEP * 16
    if at != len(raw):
        raise ValueError("bytes after the last record")
    return batch, out


def fits(t, f, tic=123, tmag=15.0, flags=None):
    """a small light curve file with the columns of a TESS-Gaia file, for the self-check and the tests"""
    def block(cards):
        text = "".join(c.ljust(80) for c in cards + ["END"])
        return (text + " " * (-len(text) % 2880)).encode()
    n = len(t)
    head = block(["SIMPLE  =                    T", "BITPIX  =                    8", "NAXIS   =                    0",
                  "TICID   = '%d'" % tic, "RA_OBJ  =    244.7384645411914", "DEC_OBJ =    19.17581333743008", "TESSMAG =    %r" % tmag])
    cols = [("time", "D"), ("cal_aper_flux", "E"), ("cadence_num", "J"), ("TESS_flags", "I"), ("TGLC_flags", "I")]
    table = block(["XTENSION= 'BINTABLE'", "BITPIX  =                    8", "NAXIS   =                    2", "NAXIS1  =                   20",
                   "NAXIS2  = %20d" % n, "PCOUNT  =                    0", "GCOUNT  =                    1", "TFIELDS =                    5"]
                  + ["TTYPE%d  = '%s'" % (i + 1, c) for i, (c, _) in enumerate(cols)] + ["TFORM%d  = '%s'" % (i + 1, k) for i, (_, k) in enumerate(cols)])
    rows = np.zeros(n, [("t", ">f8"), ("f", ">f4"), ("c", ">i4"), ("a", ">i2"), ("b", ">i2")])
    rows["t"], rows["f"], rows["c"] = t, f, np.arange(n)
    if flags is not None:
        rows["a"] = flags
    data = rows.tobytes()
    return head + table + data + b"\0" * (-len(data) % 2880)


def synthetic(seed, n, cadence, tmag, tic, points=14, factor=0.97):
    """a light curve file made from integers only, so the Rust tests make the same one: noise from a linear
    congruential generator, a 3% dip of 14 points every 389 (or `points` points times `factor`), a flag every 50
    points, half a day of gap after point 1,700"""
    x, t, f, flags = seed, [], [], []
    for i in range(n):
        x = (x * 6364136223846793005 + 1442695040888963407) % 2 ** 64
        v = 1000.0 + ((x >> 33) % 2001 - 1000) * 0.002
        t.append(2400.0 + i * (cadence / 1440) + (0.5 if i >= 1700 else 0.0))
        f.append(v * factor if i % 389 < points else v)
        flags.append(1 if i % 50 == 7 else 0)
    return fits(np.array(t), np.array(f, np.float32), tic, tmag, np.array(flags))


VECTOR_FILES = [  # key, seed, points, cadence in minutes, TESS magnitude, TIC
    ("s0050/v/ten.fits", 1, 3400, 10, 15.0, 123), ("s0012/v/thirty.fits", 2, 1300, 30, 14.25, 456),
    ("s0050/v/bright.fits", 3, 3400, 10, 12.0, 789), ("s0050/v/short.fits", 4, 500, 10, 15.5, 1011)]


def vectors(path):
    """writes vectors/sky-search-archive.txt: the files, a batch of version 2 that names them, and its result"""
    files = {PREFIX + k: synthetic(*v) for k, *v in VECTOR_FILES}
    files[PREFIX + "s0050/v/broken.fits"] = b"SIMPLE  =                    T" + b" " * 100
    items = [(k, False) for k in files] + [(PREFIX + "s0050/v/ten.fits", True), (PREFIX + "s0050/v/gone.fits", False)]
    raw = write_list(items)
    result = run_list(raw, files.get)
    _, recs = read_result(result)
    with open(path, "w", newline="\n") as f:
        f.write("neb-sky-search-archive-vectors 1\n")
        for k, *v in VECTOR_FILES:
            f.write("file %s %s\n" % (PREFIX + k, " ".join(map(str, v))))
        f.write("bytes %s %s\n" % (PREFIX + "s0050/v/broken.fits", files[PREFIX + "s0050/v/broken.fits"].hex()))
        for (k, flipped), r in zip(items, recs):
            f.write("record %s %d %d %d %s\n" % (k, flipped, r["status"], len(r["slots"]), S.blake3(r["bytes"]).hex()))
        f.write("batch %s %s\n" % (raw.hex(), S.blake3(result).hex()))
    return [r["status"] for r in recs]


def check():
    rng = np.random.default_rng(3)
    t = 2400.0 + np.arange(3400) * (10 / 1440)
    f = 1000.0 * (1 + 0.002 * rng.standard_normal(t.size))
    f[((t - 2401.3) % 2.7) < 0.1] *= 0.97  # a dip of 2.4 hours every 2.7 days
    flags = (rng.random(t.size) < 0.02).astype(int)
    good = fits(t, f.astype(np.float32), flags=flags)
    files = {PREFIX + "s0050/a/good.fits": good, PREFIX + "s0050/a/bright.fits": fits(t, f.astype(np.float32), tmag=12.0),
             PREFIX + "s0050/a/short.fits": fits(t[:500], f[:500].astype(np.float32)), PREFIX + "s0050/a/bad.fits": b"SIMPLE  =" + b" " * 3000}
    items = [(k, False) for k in files] + [(PREFIX + "s0050/a/good.fits", True), (PREFIX + "s0050/a/gone.fits", False)]
    raw = write_list(items)
    assert read_list(raw) == items
    result = run_list(raw, files.get)
    batch, recs = read_result(result)
    assert batch == S.blake3(raw) and [r["status"] for r in recs] == [SEARCHED, NOT_FAINT, TOO_FEW, UNREADABLE, SEARCHED, MISSING]
    best = recs[0]["entries"][0]
    assert abs(best[1] / S.UNIT / 24 - 2.7) < 0.01, best
    assert (recs[4]["slots"] == flip(recs[0]["slots"])).all() and recs[0]["tic"] == 123
    assert all(S.slow_score(recs[0]["slots"], p, a, q) == s for s, p, a, q in recs[0]["entries"] if s)
    for bad in (raw + b"x", raw.replace(b"mast/hlsp/tglc/s0050/a/bad", b"mast/hlsp/tglc/s0050/../bad")):
        try:
            read_list(bad)
            raise AssertionError("a bad list was read")
        except ValueError:
            pass
    print("ok: %d items, best period %.4f d, %d bytes of result" % (len(items), best[1] / S.UNIT / 24, len(result)))


if __name__ == "__main__":
    if sys.argv[1:] == ["--check"]:
        check()
    elif sys.argv[1:] == ["--vectors"]:
        print(vectors(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "vectors", "sky-search-archive.txt")))
    else:
        open(sys.argv[2], "wb").write(run_list(open(sys.argv[1], "rb").read()))
