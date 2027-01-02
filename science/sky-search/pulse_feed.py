"""Server side of version 5 of the sky search, the part that runs by itself (spec/sky-search.md section 31): it picks
the small stars among the light curves version 2 has searched, keeps the queue of a batch server filled with lists of
their files, and sorts the brightenings the miners agree on.

    python pulse_feed.py watch DB [--ahead 20] [--size 64] [--every 600]
    python pulse_feed.py found DB [--all]       the signals kept, the strongest first
    python pulse_feed.py --check                the self-check, without network

Which stars. A dark companion of mass M on an orbit of radius a brightens a star of radius R by 8 G M a / (c^2 R^2),
for at most P R / (pi a), once per orbit of period P. On a star like the Sun, a white dwarf on an orbit of three days
gives one part in ten thousand. On a dwarf of 0.3 solar radius, ten solar masses on the same orbit give 3.6% for 22
minutes. So only the late K and M dwarfs go in: the Gaia DR3 sources with a parallax known to 20%, an absolute magnitude of 7.5 or fainter and a
color BP-RP of 1.5 or redder, about one faint star in fifteen. Their radius and mass come from a coarse table of the
dwarf sequence, good to about 15%.

What is kept. For each agreed batch, the top entry of each light curve with a strength of 7 or more, measured again
passage by passage on the slots the miners returned. A signal waits for a closer look when its strength is 8 or more,
three passages or more stand out and none carries half of it, no dip of the same strength repeats at the same period
(a spotted star, a pulsator, a binary), and its height and duration are those of a lens of 0.8 to 100 solar masses.
The flipped copies are kept apart: what noise alone gives.

The closer look, one signal every `every` seconds, the strongest first:
  - the period shared by more than three other stars of the same camera CCD is a mark of the instrument;
  - the same passages in the images of the sky (a 3 x 3 sum on the star minus the sky): a brightening absent from the
    pixels of the star comes from a neighbor, and the variable stars within 30 arcminutes at that period are named;
  - the other sectors of the star: its files are looked up in the archive and each is scanned at the period the first
    sector allows. A signal that comes back stands above the same scan started at 200 other phases.
Only a signal that comes back in another sector is a candidate. One sector alone cannot tell a lens from three flares
of a red dwarf that happen to be evenly spaced: the images show both.
"""
import argparse
import concurrent.futures as cf
import math
import os
import re
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request

import numpy as np

import archive as A
import batch_server as B
import pulse as P
import sky_ref as S
from prepare import SCALE

SCHEMA = """
create table if not exists pulse_seen (batch text primary key);
create table if not exists pulse_star (gaia text, sector integer, key text, radius real, mass real, batch text,
                                       primary key (gaia, sector));
create table if not exists pulse_signal (batch text, idx integer, gaia text, sector integer, ccd text, tic text,
                                         ra real, dec real, tmag real, flipped integer, period real, t0 real,
                                         dur_min real, height real, mes real, dip real, passages integer, seen integer,
                                         lens real, verdict text, detail text, tries integer default 0, at real,
                                         primary key (batch, idx));
create index if not exists pulse_waiting on pulse_star (sector) where batch is null;
create index if not exists pulse_ccd on pulse_signal (sector, ccd);
"""
GAIA = "https://gea.esac.esa.int/tap-server/tap/sync"
FIRST = 27  # the first sector imaged every 10 minutes: before it a pulse of 20 minutes is less than one image
NOTED, MES = 7.0, 8.0  # the strength of a signal that is written down, and of one that gets a closer look
TRIES = 3  # closer looks at one signal before it is left: a service may be away for long
OTHERS = 200  # other phases a signal is compared with in another sector
BACK = 5.0  # the least score of a signal that comes back, in scatters of the mean of its points
ZERO = 20.44  # TESS magnitude of one electron per second
AU_KM, RSUN_KM, GM_KM = 1.496e8, 695700.0, 1.4766  # GM_KM: G times the mass of the Sun over c squared
# ponytail: absolute G magnitude to radius and mass of a dwarf, a coarse table (Pecaut & Mamajek sequence), good to
# about 15%; a fitted relation before a mass is published
MG = [6.9, 7.7, 8.2, 8.8, 9.5, 10.4, 11.6, 13.2, 14.5]
RADIUS = [0.70, 0.65, 0.59, 0.50, 0.45, 0.36, 0.27, 0.19, 0.13]
MASS = [0.70, 0.64, 0.57, 0.50, 0.44, 0.36, 0.23, 0.16, 0.10]


def gaia(ids):
    """{source: (G, BP-RP, parallax in mas, parallax over its error)} of Gaia DR3 sources, from the archive of ESA; a
    source without a color or a parallax is left out"""
    assert all(i.isdigit() for i in ids)
    q = "SELECT source_id,phot_g_mean_mag,bp_rp,parallax,parallax_over_error FROM gaiadr3.gaia_source WHERE source_id IN (%s)" % ",".join(ids)
    data = urllib.parse.urlencode({"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": q}).encode()
    with urllib.request.urlopen(urllib.request.Request(GAIA, data=data, headers={"user-agent": "neb-sky"}), timeout=180) as r:
        lines = r.read().decode().splitlines()[1:]
    out = {}
    for line in lines:
        c = line.split(",")
        try:
            out[c[0]] = tuple(float(v) for v in c[1:5])
        except ValueError:
            pass
    return out


def small(g, color, parallax, sure):
    """(radius, mass) in solar units of a late K or M dwarf, None for any other star"""
    if sure < 5 or parallax <= 0:
        return None
    mg = g + 5 * math.log10(parallax) - 10
    if mg < 7.5 or color < 1.5 or mg > 2.6 * color + 8.2:  # the last: far below the dwarf sequence, a white dwarf or a bad color
        return None
    return float(np.interp(mg, MG, RADIUS)), float(np.interp(mg, MG, MASS))


def cut(con, rows, rng, get=A.fetch):
    """one batch of version 5 from (gaia, sector, key) of stars that wait: a tenth go in twice, the second time
    flipped, and the server reads the files of KNOWN items itself and keeps their records, as in version 2. The light
    curves are not written to `curve`, which counts what version 2 searched: the batch names them."""
    items = [(k, False) for _, _, k in rows] + [(k, True) for _, _, k in rows if rng.random() < 0.1]
    items = [items[i] for i in rng.permutation(len(items))]
    raw = A.write_list(items, P.VERSION)
    h = S.blake3(raw).hex()
    con.execute("insert into batch (hash, raw, made, version, sifted) values (?, ?, ?, ?, 1)", (h, raw, time.time(), P.VERSION))
    for idx in rng.choice(len(items), min(B.KNOWN, len(items)), replace=False).tolist():
        con.execute("insert into curve (batch, idx, known) values (?, ?, ?)", (h, idx, A.record(get(items[idx][0]), items[idx][1], P.JOB)))
    con.executemany("update pulse_star set batch = ? where gaia = ? and sector = ?", [(h, g, s) for g, s, _ in rows])
    con.commit()
    print("batch %s: %d keys, version %d" % (h[:12], len(items), P.VERSION), flush=True)
    return h


def feed(con, a, rng, ask=gaia, get=A.fetch):
    """one step of the queue, and whether it did anything: a batch cut when `size` stars wait, else the stars of up to
    30 agreed batches of version 2 asked to Gaia. Nothing while `ahead` batches wait for miners."""
    if con.execute("select count(*) from batch where state = 'open' and version = ?", (P.VERSION,)).fetchone()[0] >= a.ahead:
        return False
    rows = con.execute("select gaia, sector, key from pulse_star where batch is null order by sector limit ?", (a.size,)).fetchall()
    if len(rows) == a.size:
        cut(con, rows, rng, get)
        return True
    new = [h for h, in con.execute("select hash from batch where version = 2 and state = 'agreed' and hash not in (select batch from pulse_seen) limit 30")]
    stars = {(g, s): k for h in new for g, s, k in con.execute(
        "select gaia, sector, key from curve where batch = ? and flipped = 0 and coalesce(status, 0) = 0 and key is not null and sector >= ?", (h, FIRST))}
    known = ask(sorted({g for g, _ in stars})) if stars else {}
    kept = [(g, s, k, *small(*known[g])) for (g, s), k in stars.items() if g in known and small(*known[g])]
    con.executemany("insert or ignore into pulse_star values (?, ?, ?, ?, ?, null)", kept)
    con.executemany("insert or ignore into pulse_seen values (?)", [(h,) for h in new])
    con.commit()
    if new:
        print("%d batches of version 2 read: %d small dwarfs among %d stars" % (len(new), len(kept), len(stars)), flush=True)
    return bool(new)


def strongest(x, period):
    """the strength of the best box of the other sign at a period of the grid, in the unit of a signal: a dip, since
    the slots changed sign. A wave has both."""
    k = np.flatnonzero(x != S.NO_DATA)
    v, g = x[k].astype(np.int64), P.GRID
    m = (period + g.bin - 1) // g.bin
    b = (k * S.UNIT + S.UNIT // 2) % period // g.bin
    s, r, n, best = np.bincount(b, v, m), np.bincount(b, minlength=m), len(k), 0.0
    for w in g.widths:
        inside, count = (np.convolve(np.concatenate([c, c[:w - 1]]), np.ones(w), "valid") for c in (s, r))
        ok = (count >= S.MIN_IN) & (n - count >= S.MIN_IN)
        z = (n * inside - count * v.sum()) / np.sqrt(np.maximum(count * (n - count), 1) * n) / SCALE
        best = max(best, float(np.where(ok, z, 0.0).max()))
    return best


def events(t, y, p, t0, w):
    """(height, points) of each passage with data: the mean inside the box over the median just around it"""
    out, far = [], max(4 * w, 0.125)
    for j in range(math.floor((t[0] - t0) / p), math.ceil((t[-1] - t0) / p) + 1):
        d = np.abs(t - (t0 + j * p))
        inside, near = d <= w / 2, (d > w) & (d < far)
        if inside.sum() >= max(1, int(0.6 * w * P.PER_DAY)) and near.sum() >= 8:
            out.append((float(y[inside].mean() - np.median(y[near])), int(inside.sum())))
    return out


def measure(x, entry):
    """the top entry of a record, passage by passage, on slots in scatters with a brightening up: its box in days from
    slot 0, its strength, the strength of a dip at the same period, the passages with data, those that stand out, the
    share of the strongest and the mean height"""
    k = np.flatnonzero(x != S.NO_DATA)
    t, y = k / P.PER_DAY, -x[k] / SCALE
    p, t0, w = P.box(entry)
    ev = events(t, y, p, t0, w)
    sn = np.array([h * math.sqrt(n) for h, n in ev])
    pos = sn.clip(0) ** 2
    d = np.abs((t - t0 + p / 2) % p - p / 2)
    inside, around = d <= w / 2, (d > w) & (d < max(4 * w, 0.125))
    return {"p": p, "t0": t0, "w": w, "mes": math.sqrt(entry[0] / len(k)) / SCALE, "dip": strongest(x, entry[1]), "n": len(ev),
            "seen": int((sn > 2).sum()), "top": float(pos.max() / pos.sum()) if pos.sum() > 0 else 1.0,
            "h": float(y[inside].mean() - np.median(y[around])) if inside.any() and around.any() else 0.0}


def lens(height, p, radius, mass):
    """(mass in suns of the lens that gives a brightening of `height` on a star of this radius and mass, on an orbit
    of p days; minutes its longest passage lasts)"""
    m = 1.0
    for _ in range(60):  # the orbit depends on the mass of the lens: settles in a few turns
        a = AU_KM * (m + mass) ** (1 / 3) * (p / 365.25) ** (2 / 3)
        m = height * (radius * RSUN_KM) ** 2 / (8 * GM_KM * a)
    return m, p / math.pi * radius * RSUN_KM / a * 1440


def judge(m, scale, radius, mass):
    """(why a signal gets no closer look or '', mass of its lens)"""
    if m["h"] <= 0:
        return "passages", 0.0
    mass, longest = lens(m["h"] * scale, m["p"], radius, mass)
    if m["mes"] < MES:
        return "weak", mass
    if m["n"] < 3 or m["seen"] < 3 or m["top"] > 0.5 or m["seen"] < 0.5 * m["n"]:
        return "passages", mass
    if m["dip"] >= max(5.0, 0.6 * m["mes"]):
        return "wave", mass
    if not 0.8 <= mass <= 100 or m["w"] * 1440 > 1.6 * longest + 12:
        return "not a lens", mass
    return "", mass


def sort(con):
    """writes the signals of one agreed batch of version 5, and whether there was one"""
    row = con.execute("""select b.hash, b.raw, r.raw from batch b join result r on r.batch = b.hash and r.hash = b.answer
                         where b.state = 'agreed' and b.sifted = 1 and b.version = ? limit 1""", (P.VERSION,)).fetchone()
    if not row:
        return False
    batch, raw, body = row
    for idx, ((key, flipped), r) in enumerate(zip(A.read_list(raw, P.VERSION), P.read_result(body)[1])):
        if r["status"] != A.SEARCHED or not r["entries"][0][0]:
            continue
        m = measure(r["slots"], r["entries"][0])
        if m["mes"] < NOTED:
            continue
        gaia_id, sector = re.search(r"gaiaid-(\d+)", key).group(1), int(re.search(r"/s(\d{4})/", key).group(1))
        star = con.execute("select radius, mass from pulse_star where gaia = ? and sector = ?", (gaia_id, sector)).fetchone()
        verdict, mass = ("control", 0.0) if flipped else judge(m, r["scale"], *star) if star else ("no star", 0.0)
        ccd = re.search(r"cam\d-ccd\d", key)
        con.execute("insert or replace into pulse_signal values (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, '', 0, ?)", (
            batch, idx, gaia_id, sector, ccd.group(0) if ccd else "", str(r["tic"]), r["ra"], r["dec"], r["tmag"], int(flipped), m["p"],
            r["start"] + m["t0"], m["w"] * 1440, m["h"] * r["scale"], m["mes"], m["dip"], m["n"], m["seen"], mass, verdict, time.time()))
    con.execute("update batch set sifted = 2 where hash = ?", (batch,))
    con.commit()
    return True


def name(gaia_id, sector, camera, chip):
    """the key of the light curve of a star on one camera CCD of a sector: two zeros before the identifier, then four
    folders of four digits"""
    d = "00" + gaia_id
    return "%ss%04d/cam%d-ccd%d/%s/%s/%s/%s/hlsp_tglc_tess_ffi_gaiaid-%s-s%04d-cam%d-ccd%d_tess_v1_llc.fits" % (
        A.PREFIX, sector, camera, chip, d[0:4], d[4:8], d[8:12], d[12:16], gaia_id, sector, camera, chip)


def exists(key):
    try:
        urllib.request.urlopen(urllib.request.Request(A.ARCHIVE + key, method="HEAD", headers={"user-agent": "neb-sky"}), timeout=30).close()
        return True
    except urllib.error.HTTPError as e:
        if e.code in (403, 404):
            return False
        raise


SECTORS = []  # the sectors of the archive, listed once


def files(gaia_id):
    """the keys of every light curve of a star in the archive: nothing says which camera saw it in which sector, so
    each of the 16 camera CCDs of each sector is asked"""
    if not SECTORS:
        import hunt_faint as H
        SECTORS.extend(int(d[-5:-1]) for d in H.listing(A.PREFIX, dirs=True) if re.search(r"/s\d{4}/$", d))
    keys = [name(gaia_id, s, c, d) for s in SECTORS for c in range(1, 5) for d in range(1, 5)]
    with cf.ThreadPoolExecutor(24) as ex:
        return [k for k, there in zip(keys, ex.map(exists, keys)) if there]


def scan(t, y, p, t0, w, shifts, rel=0.002):
    """the best score of a box of width w at each phase t0 + shifts, over the periods one sector allows around p: the
    mean of the points inside over the median of all, in scatters of that mean. The step between two periods lets
    the box drift by a quarter of its width at the distance of these times."""
    best, base = np.zeros(len(shifts)), y - np.median(y)
    for q in np.arange(p * (1 - rel), p * (1 + rel), (w / 4) / max(abs(t.mean() - t0), 1.0) * p):
        inside = np.abs((t[None, :] - t0 - shifts[:, None] + q / 2) % q - q / 2) <= w / 2
        n = inside.sum(axis=1)
        best = np.maximum(best, np.where(n >= 2, (inside * base).sum(axis=1) / np.sqrt(np.maximum(n, 1)), 0.0))
    return best


def returns(gaia_id, sector, p, t0, w, rng, files=files, get=A.fetch):
    """(verdict, notes): does a signal come back in the other sectors of its star"""
    notes, back = [], 0
    shifts = np.concatenate([[0.0], rng.uniform(0.1 * p, 0.9 * p, OTHERS)])
    for key in files(gaia_id):
        other = int(re.search(r"/s(\d{4})/", key).group(1))
        raw = None if other == sector else get(key)
        status, _, x, start, _ = A.star(raw, P.JOB) if raw else (A.MISSING, None, None, 0.0, 0.0)
        if status != A.SEARCHED:
            continue
        k = np.flatnonzero(x != S.NO_DATA)
        best = scan(start + k / P.PER_DAY, -x[k] / SCALE, p, t0, w, shifts)
        back += bool(best[0] >= BACK and best[0] > best[1:].max())
        notes.append("sector %d: %.1f, other phases %.1f at most" % (other, best[0], best[1:].max()))
    return ("returns" if back else "does not return" if notes else "one sector"), notes


def tesscut(ra, dec, sector):
    """(times, frames, column and row of the star) of the 11 x 11 pixels around a star in one sector, None when the
    cutout service does not answer"""
    import pixel_test as X
    from astropy.wcs import WCS
    cut = X.cutout(ra, dec, sector)
    if cut is None:
        return None
    t, frames = X.frames(cut)
    x, y = WCS(cut[2].header).all_world2pix([[ra, dec]], 0)[0]
    return t, frames, int(round(x)), int(round(y))


def images(view, tmag, p, t0, w, height):
    """('seen', 'absent', 'unclear' or '', note): the passages of a signal in the pixels of its star, a 3 x 3 sum
    minus the median of the pixels three or more away; `height` is the brightening of the light curve"""
    if view is None:
        return "", "images: no answer"
    t, frames, xi, yi = view
    yy, xx = np.indices(frames.shape[1:])
    sky = np.median(frames[:, np.hypot(yy - yi, xx - xi) >= 3], axis=1)
    flux = frames[:, yi - 1:yi + 2, xi - 1:xi + 2].sum(axis=(1, 2)) - 9 * sky
    found = np.array([h for h, _ in events(t, flux, p, t0, w)])
    if len(found) < 3:
        return "", "images: %d passages only" % len(found)
    expected = height * 10 ** (0.4 * (ZERO - tmag))
    m, e = found.mean(), found.std(ddof=1) / math.sqrt(len(found))
    verdict = "seen" if m > 3 * e and m > 0.5 * expected else "absent" if m < 0.3 * expected and e < 0.35 * expected else "unclear"
    return verdict, "images: %+.1f +- %.1f e/s for %.1f expected, %s" % (m, e, expected, verdict)


def neighbors(ra, dec, p):
    import follow_up as F
    return F.neighbours(ra, dec, p, 1800.0)


def vet(con, rng, view=tesscut, near=neighbors, files=files, get=A.fetch):
    """the closer look at the strongest signal that waits, and whether there was one"""
    row = con.execute("""select batch, idx, gaia, sector, ccd, ra, dec, tmag, period, t0, dur_min, height from pulse_signal
                         where verdict = '' and tries < ? order by mes desc limit 1""", (TRIES,)).fetchone()
    if not row:
        return False
    batch, idx, gaia_id, sector, ccd, ra, dec, tmag, p, t0, minutes, height = row
    con.execute("update pulse_signal set tries = tries + 1 where batch = ? and idx = ?", (batch, idx))
    con.commit()  # a service away puts this look off: after TRIES the signal is left as it is
    # ponytail: counted when the signal is looked at, so a crowd that comes later does not take the verdict back;
    # count again over the whole table before a signal is published
    shared = sum(con.execute("select count(*) from pulse_signal where sector = ? and ccd = ? and flipped = 0 and period between ? and ?",
                             (sector, ccd, q * 0.996, q * 1.004)).fetchone()[0] for q in (p, 2 * p, p / 2)) - 1
    verdict, notes, w = "shared period", ["%d other stars of %s at this period" % (shared, ccd)], minutes / 1440
    if shared <= 3:
        seen, note = images(view(ra, dec, sector), tmag, p, t0, w, height)
        listed = near(ra, dec, p)
        notes = [note, "variables at this period within 30': %s" % (", ".join(listed) or "none")]
        verdict, more = ("look-alike", []) if seen == "absent" else returns(gaia_id, sector, p, t0, w, rng, files, get)
        notes += more
    con.execute("update pulse_signal set verdict = ?, detail = ?, at = ? where batch = ? and idx = ?", (verdict, "; ".join(notes), time.time(), batch, idx))
    con.commit()
    print("signal of Gaia DR3%s, sector %d: %s" % (gaia_id, sector, verdict), flush=True)
    return True


def watch(a):
    from keep_on import keep_on
    con, rng, last = B.db(a.db, True), np.random.default_rng(), [0.0]
    con.executescript(SCHEMA)

    def step():
        did = feed(con, a, rng) or sort(con)
        if time.time() - last[0] >= a.every and vet(con, rng):
            last[0] = time.time()
        return 0 if did else 60

    keep_on(con, step)


def found(a):
    con = B.db(a.db)
    one = lambda q: con.execute(q).fetchone()[0]  # noqa: E731
    print("%d small dwarfs, %d in batches; batches: %d agreed, %d sorted; signals: %d, and %d from flipped copies" % (
        one("select count(*) from pulse_star"), one("select count(*) from pulse_star where batch is not null"),
        one("select count(*) from batch where version = 5 and state = 'agreed'"), one("select count(*) from batch where version = 5 and sifted = 2"),
        one("select count(*) from pulse_signal where flipped = 0"), one("select count(*) from pulse_signal where flipped = 1")))
    kinds = "" if a.all else "where verdict in ('', 'returns', 'one sector', 'does not return', 'look-alike', 'shared period')"
    for r in con.execute("select tic, gaia, sector, tmag, period, dur_min, height, mes, seen, passages, lens, verdict, detail from pulse_signal %s order by verdict != 'returns', mes desc" % kinds):
        print("TIC %-10s Gaia DR3%s sector %d T=%.1f P=%.4f d, %2.0f min, %+.2f %%, strength %.1f, %d of %d passages, lens %.1f Msun: %s%s" % (
            *r[:6], 100 * r[6], *r[7:11], r[11] or "waits", " | " + r[12] if r[12] else ""))


def check():
    assert abs(small(16.4, 2.5, 3.0, 20.0)[0] - 0.5) < 0.02  # absolute magnitude 8.8
    assert small(10.0, 1.0, 3.0, 20.0) is None and small(16.4, 2.5, 3.0, 2.0) is None and small(16.0, 0.2, 20.0, 50.0) is None
    m, longest = lens(0.036, 3.0, 0.3, 0.3)  # ten solar masses at three days around a dwarf of 0.3 solar radius
    assert 8 < m < 12 and 18 < longest < 26, (m, longest)
    good = {"p": 3.0, "t0": 0.0, "w": 20 / 1440, "mes": 12.0, "dip": 2.0, "n": 8, "seen": 7, "top": 0.2, "h": 3.6}  # heights in scatters of 1%
    assert [judge(good | change, 0.01, 0.3, 0.3)[0] for change in ({}, {"mes": 7.5}, {"seen": 2}, {"top": 0.7}, {"dip": 9.0}, {"h": 0.1}, {"w": 60 / 1440})] == [
        "", "weak", "passages", "passages", "wave", "not a lens", "not a lens"]
    rng, a = np.random.default_rng(5), argparse.Namespace(ahead=2, size=4)
    t = 2400.0 + np.arange(3700) * (10 / 1440)
    t = t[(t < 2412.0) | (t > 2413.2)]

    def light(seed, pulse=0.0, start=0.0):
        f = 1000.0 * (1 + 0.01 * np.random.default_rng(seed).standard_normal(t.size))
        f[((t + start - 2401.3) % 2.31) < 0.021] *= 1 + pulse  # three points every 2.31 days
        return A.fits(t + start, f.astype(np.float32))

    # six stars searched by version 2: a pulse of 4%, the same pulse with nothing in another sector, two quiet ones,
    # a giant and a star Gaia does not know; the first two have a file in a later sector
    stars = {g: name(g, 50, 1, 2) for g in ("101", "102", "103", "104", "105", "106")}
    sky = {stars["101"]: light(1, 0.04), stars["102"]: light(2, 0.04), stars["103"]: light(3), stars["104"]: light(4)}
    sky[name("101", 77, 3, 1)] = light(7, 0.04, start=300 * 2.31)  # the pulses come back, 300 orbits later
    sky[name("102", 77, 3, 1)] = light(8, start=300 * 2.31)
    con = B.db(os.path.join(tempfile.mkdtemp(), "sky.db"), True)
    con.executescript(SCHEMA)
    con.execute("insert into batch (hash, raw, made, state, version, sifted) values ('old', x'', 1, 'agreed', 2, 1)")
    for idx, (g, k) in enumerate(stars.items()):
        con.execute("insert into curve (batch, idx, gaia, flipped, sector, key, status) values ('old', ?, ?, 0, 50, ?, 0)", (idx, g, k))
    con.execute("insert into curve (batch, idx, gaia, flipped, sector, key, status) values ('old', 9, '107', 0, 12, 'early', 0)")
    asked = []

    def away(*where):
        raise urllib.error.URLError("away")

    def ask(ids):
        asked.append(ids)
        return {g: (16.4, 2.5, 3.0, 20.0) for g in ids if g != "106"} | {"105": (10.0, 1.0, 3.0, 20.0)}

    searched, lines = B.counts(con)["light_curves"], con.execute("select count(*) from curve").fetchone()[0]
    assert feed(con, a, rng, ask, sky.get) and asked == [["101", "102", "103", "104", "105", "106"]]  # not the star of sector 12
    assert [g for g, in con.execute("select gaia from pulse_star order by gaia")] == ["101", "102", "103", "104"]
    try:  # the archive away when a batch is cut: nothing is written, the stars still wait
        feed(con, a, rng, ask, away)
        raise AssertionError("a batch was cut without its known records")
    except urllib.error.URLError:
        con.rollback()
    assert not con.execute("select count(*) from batch where version = 5").fetchone()[0]
    assert feed(con, a, rng, ask, sky.get) and not feed(con, a, rng, ask, sky.get) and len(asked) == 1  # one batch, then nothing waits
    (batch, raw), = con.execute("select hash, raw from batch where version = 5").fetchall()
    assert B.counts(con)["light_curves"] == searched and B.counts(con)["open"]["v5"] == 1 and B.counts(con)["to_sort"] == 0
    assert con.execute("select count(*) from curve").fetchone()[0] == lines + B.KNOWN
    # the miners: a right result passes the batch server, a wrong one does not, and two that agree close the batch
    body = P.run_list(raw, sky.get)
    assert B.check(con, batch, raw, body) == "" and B.compute(raw, 5)[:44] == body[:44]
    assert B.check(con, batch, raw, P.run_list(raw, lambda k: None)) == "wrong entries"  # a miner that read no file
    assert B.check(con, batch, raw, A.run_list(A.write_list(A.read_list(raw, 5)), sky.get)) == "not a result file"  # version 2
    for miner in "ab":
        con.execute("insert into result values (?, ?, ?, ?, 1, '', '', '')", (batch, miner, B.hashlib.sha256(body).hexdigest(), body))
    B.agree(con, batch)
    assert sort(con) and not sort(con)
    got = {g: (v, p, m, d) for g, v, p, m, d in con.execute("select gaia, verdict, period, mes, dip from pulse_signal where flipped = 0")}
    assert got["101"][0] == got["102"][0] == "" and abs(got["101"][1] - 2.31) < 0.01 and got["101"][2] > 12, got
    assert set(got) == {"101", "102"} and got["101"][3] < 5, got  # the quiet stars stay below what is written down
    # the strength of an entry, found again by folding the slots: the flipped slots turn the dip into the rise
    recs = P.read_result(body)[1]
    top = max((r for r in recs if r["status"] == A.SEARCHED), key=lambda r: r["entries"][0][0])
    assert abs(strongest(A.flip(top["slots"]), top["entries"][0][1]) - measure(top["slots"], top["entries"][0])["mes"]) < 0.01
    # the closer look: in the images and back in sector 77, in the images and not back, then absent from the images
    times = t[::3]

    def view(lit):
        frames = 50.0 + np.random.default_rng(9).standard_normal((times.size, 11, 11))
        frames[:, 4:7, 4:7] += 300.0 / 9 * (1 + 0.04 * lit * (((times - 2401.3) % 2.31) < 0.021))[:, None, None]
        return lambda ra, dec, sector: (times, frames, 5, 5)

    here = lambda g: [k for k in sky if "gaiaid-%s-" % g in k]  # noqa: E731
    tmag = 20.44 - 2.5 * math.log10(300.0)
    con.execute("update pulse_signal set tmag = ? where flipped = 0", (tmag,))
    order = [g for g, in con.execute("select gaia from pulse_signal where verdict = '' order by mes desc")]
    for g in order:
        assert vet(con, rng, view(1), lambda ra, dec, p: [], here, sky.get)
    assert not vet(con, rng, view(1), lambda ra, dec, p: [], here, sky.get)
    verdicts = dict(con.execute("select gaia, verdict from pulse_signal where flipped = 0 and gaia in ('101', '102')"))
    assert verdicts == {"101": "returns", "102": "does not return"}, (verdicts, con.execute("select gaia, detail from pulse_signal").fetchall())
    con.execute("update pulse_signal set verdict = '', tries = 0 where gaia = '101'")
    assert vet(con, rng, view(0), lambda ra, dec, p: ["V1 (2.31 d, 900\")"], here, sky.get)
    verdict, detail = con.execute("select verdict, detail from pulse_signal where gaia = '101' and flipped = 0").fetchone()
    assert verdict == "look-alike" and "V1" in detail, (verdict, detail)
    # a service away: the look is put off, and after TRIES the signal is left
    con.execute("update pulse_signal set verdict = '', tries = 0 where gaia = '101'")
    for _ in range(TRIES):
        try:
            vet(con, rng, view(1), away, here, sky.get)
            raise AssertionError("a look went on without its catalog")
        except urllib.error.URLError:
            pass
    assert not vet(con, rng, view(1), away, here, sky.get)
    print("ok: 4 small dwarfs of 6 stars, a batch of %d keys, %d signals, one comes back in another sector" % (len(A.read_list(raw, 5)), len(got)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("command", nargs="?", choices=("watch", "found"))
    ap.add_argument("db", nargs="?")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--ahead", type=int, default=20, help="batches that may wait for miners")
    ap.add_argument("--size", type=int, default=64, help="stars of a batch")
    ap.add_argument("--every", type=float, default=600.0, help="seconds between two closer looks")
    ap.add_argument("--all", action="store_true", help="found: also the signals that got no closer look")
    a = ap.parse_args()
    if a.check:
        sys.exit(check())
    if not a.command or not a.db:
        ap.error("a command and a database")
    (watch if a.command == "watch" else found)(a)
