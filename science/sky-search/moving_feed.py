"""Server side of version 4 of the sky search, the part that runs by itself: it reads the full-frame images of a
camera CCD from the public archive, band of rows after band, and keeps the queue of a batch server filled with
stacks for the miners (moving_batch.py makes the stacks, spec/sky-search.md section 28 says what they hold).

    python moving_feed.py watch DB DIR [--sectors 1 26] [--ahead 4] [--every 6]
    python moving_feed.py plan DB [--sectors 1 26]      the fields in the order they are searched
    python moving_feed.py --check                       the self-check, without network

Which sky. A distant body of the solar system stays near the plane of the planets unless its orbit is steep, and the
fields within 30 degrees of that plane have been searched in these images already. This search takes the rest: the
CCDs whose center is 36 degrees or more from the ecliptic, where only an object on a steep orbit can be, and every
direction of motion. The fields nearest the plane of the Milky Way come first: the other surveys are the least
complete where the stars are the densest.

How much. A band is 256 rows of every image of a sector, about 2 MB an image, so 2 to 3 GB for a sector of images
taken every 30 minutes, the first 26. `--every` is the hours between two bands and sets what the server downloads
in a day. A band gives a row of tiles, each one stack; a tile is cut when fewer than `--ahead` stacks wait for
miners. DIR holds the bins of the band being cut, about half a gigabyte.

What comes back. When two miners agree on a stack, its strongest paths are kept with the place of the tile
(`python moving_batch.py --found DB`) and the stack itself is dropped. A strong path in one sector is a place to
look, not a detection.
"""
import argparse
import concurrent.futures as cf
import json
import math
import os
import re
import sys
import time
import warnings

import numpy as np

import images as I
import moving_batch as B
import moving_ref as M
import strips as T

TILE, OVERLAP = 256, 64
STEP = TILE - OVERLAP
FAR = 36.0  # degrees from the ecliptic of the center of a CCD: its 12 degrees then lie beyond 30
LEAST_BINS = 60  # a band with fewer bins of three hours is not worth a stack
CHUNK = 48  # images read at once


def latitudes(ra, dec):
    """(ecliptic latitude, galactic latitude) of a place of the sky, all in degrees"""
    a, d = math.radians(ra), math.radians(dec)
    tilt = math.radians(23.4392911)
    ecliptic = math.asin(math.sin(d) * math.cos(tilt) - math.cos(d) * math.sin(tilt) * math.sin(a))
    pole_a, pole_d = math.radians(192.85948), math.radians(27.12825)  # the north pole of the Milky Way
    galactic = math.asin(math.sin(d) * math.sin(pole_d) + math.cos(d) * math.cos(pole_d) * math.cos(a - pole_a))
    return math.degrees(ecliptic), math.degrees(galactic)


def center(header):
    """(RA, Dec) of the middle of the science pixels of a CCD, from the header of one of its images"""
    from astropy.io import fits
    from astropy.wcs import WCS
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # dates that astropy rewrites
        w = WCS(fits.Header.fromstring(header))
    sky = w.all_pix2world([[(T.COLUMNS[0] + T.COLUMNS[1]) / 2, T.SCIENCE_ROWS / 2]], 0)
    return float(sky[0][0]), float(sky[0][1])


def one_header(archive, sector, camera, chip):
    """the image header of one image of a camera CCD, as text, read with a few requests; '' when it has no image"""
    days = [d for year in archive.list("%ss%04d/" % (I.ROOT, sector), True) for d in archive.list(year, True)]
    for day in days[len(days) // 2:] + days[:len(days) // 2]:
        keys = [k for k in archive.list("%s%d-%d/" % (day, camera, chip), False) if k.endswith("_ffic.fits")]
        if keys:
            raw = archive.range(keys[0], 0, 4 * I.HEAD - 1, True)  # the headers of the first sectors are the longest
            _, at = I.A.header(raw, 0)
            _, end = I.A.header(raw, at)
            return raw[at:end].decode("ascii", "replace")
    return ""


def plan(archive, first, last, where=center):
    """the fields to search, in order: [distance from the plane of the Milky Way, sector, camera, CCD]"""
    held = {int(d[-5:-1]) for d in archive.list(I.ROOT, True) if re.search(r"/s0\d{3}/$", d)}
    out = []
    for sector in range(first, last + 1):
        for camera in range(1, 5):
            for chip in range(1, 5):
                header = one_header(archive, sector, camera, chip) if sector in held else ""
                if header:
                    ecliptic, galactic = latitudes(*where(header))
                    if abs(ecliptic) >= FAR:
                        out.append([round(abs(galactic), 2), sector, camera, chip])
        print("sector %d read, %d field(s) so far" % (sector, len(out)), flush=True)
    return sorted(out)


def starts(size):
    """the first row, or column, of each band, or tile, of a CCD side of `size` pixels"""
    return list(range(0, max(size - OVERLAP, 1), STEP))


def band(archive, keys, first, rows, path, columns=T.COLUMNS, threads=8):
    """reads rows `first` to `first + rows` of every image and writes their means over bins of three hours to the file
    `path`, an array [bins, rows, columns] of 32-bit floats; returns the mean time of each bin, NaN for a bin with
    fewer than two good images. Images with a quality flag are left out."""
    width = columns[1] - columns[0] + 1

    def one(key):
        t, quality, start, wide, height = I.headers(archive, key)
        if quality != 0:
            return None
        if first + rows > height or columns[1] >= wide:
            raise ValueError("the band does not fit the image")
        a = start + first * wide * 4
        px = np.frombuffer(archive.range(key, a, a + rows * wide * 4 - 1), ">f4").reshape(rows, wide)
        return t, px[:, columns[0]:columns[1] + 1].astype(np.float32)

    t0, t1 = (I.headers(archive, k)[0] for k in (keys[0], keys[-1]))
    n = int((t1 - t0) / B.BIN) + 2
    total = np.lib.format.open_memmap(path, "w+", np.float32, (n, rows, width))
    total[:] = 0
    seen = np.zeros((n, rows, width), np.uint8)  # images with a value, per pixel: a bin never holds 255
    when, images = np.zeros(n), np.zeros(n, int)
    with cf.ThreadPoolExecutor(threads) as ex:
        for at in range(0, len(keys), CHUNK):
            for got in ex.map(one, keys[at:at + CHUNK]):
                if got is None:
                    continue
                t, px = got
                k = int((t - t0) / B.BIN)
                if not 0 <= k < n or images[k] == 254:
                    continue
                ok = np.isfinite(px)
                total[k] += np.where(ok, px, 0)
                seen[k] += ok
                when[k] += t
                images[k] += 1
    for k in range(n):
        total[k] = np.where(seen[k] > 0, total[k] / np.maximum(seen[k], 1), np.nan)
    total.flush()
    del total
    return np.where(images >= 2, when / np.maximum(images, 1), np.nan)


def tile_size(bins):
    """the side of a tile whose batch file stays under the size a miner reads"""
    return TILE if 32 + bins * (4 * TILE * TILE + 2 * M.MAX_SPEEDS) <= B.MOST_BYTES else TILE - OVERLAP


class Feed:
    """the state of the search in the table `state` of the batch server, so a restart goes on where it was"""

    def __init__(self, con, folder, a, archive=None, where=center, columns=T.COLUMNS, science_rows=T.SCIENCE_ROWS):
        self.con, self.folder, self.a = con, folder, a
        self.archive, self.where, self.columns, self.science_rows = archive or I.Archive(), where, columns, science_rows
        self.rng = np.random.default_rng()

    def get(self, key):
        row = self.con.execute("select value from state where key = ?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, key, value):
        if value is None:
            self.con.execute("delete from state where key = ?", (key,))
        else:
            self.con.execute("insert or replace into state values (?, ?)", (key, json.dumps(value)))
        self.con.commit()

    def waiting(self):
        return self.con.execute("select count(*) from batch where state = 'open' and version = 4").fetchone()[0]

    def next_field(self):
        """the field being read, or the next one of the plan; None when the plan is empty"""
        field = self.get("moving-field")
        if field:
            return field
        todo = self.get("moving-plan")
        if todo is None:
            todo = plan(self.archive, *self.a.sectors, self.where)
            self.put("moving-plan", todo)
        while todo:
            _, sector, camera, chip = todo.pop(0)
            self.put("moving-plan", todo)
            keys = I.image_keys(self.archive, sector, camera, chip)
            if keys:
                field = {"sector": sector, "camera": camera, "ccd": chip, "count": len(keys), "hash": I.keys_hash(keys).hex(), "band": 0}
                self.put("moving-field", field)
                return field
        return None

    def read_band(self):
        """reads the next band of rows of the field into the folder; False when no field is left"""
        field = self.next_field()
        if not field:
            return False
        rows = starts(self.science_rows)
        first = rows[field["band"]]
        height = min(TILE, self.science_rows - first)
        keys = I.image_keys(self.archive, field["sector"], field["camera"], field["ccd"])
        began = time.time()
        times = band(self.archive, keys, first, height, os.path.join(self.folder, "band.npy"), self.columns)
        np.save(os.path.join(self.folder, "times.npy"), times)
        print("sector %d camera %d CCD %d rows %d+: %d images, %d bins, %.0f s" % (
            field["sector"], field["camera"], field["ccd"], first, len(keys), np.isfinite(times).sum(), time.time() - began), flush=True)
        self.put("moving-band", {**{k: field[k] for k in ("sector", "camera", "ccd")}, "first": first, "tile": 0})
        field["band"] += 1
        self.put("moving-field", field if field["band"] < len(rows) else None)
        return True

    def cut_tile(self):
        """cuts the next tile of the band in the folder into a stack; the band is forgotten after its last tile"""
        import batch_server
        cur = self.get("moving-band")
        times = np.load(os.path.join(self.folder, "times.npy"))
        good = np.isfinite(times)
        bins = np.load(os.path.join(self.folder, "band.npy"), mmap_mode="r")
        side = tile_size(int(good.sum()))
        columns = starts(bins.shape[2]) if side == TILE else list(range(0, max(bins.shape[2] - OVERLAP, 1), side - OVERLAP))
        if good.sum() >= LEAST_BINS:
            x = columns[cur["tile"]]
            b = np.array(bins[:, :, x:x + side])[good]
            if np.isfinite(b).mean() > 0.5:
                num, den, bt = B.clean(b, times[good], self.a.modes)
                raw = B.pack(num, den, bt, 0.5 * (bt[0] + bt[-1]), self.a.vmax, self.a.vmin, self.a.step)
                name = "sector %d, camera %d, CCD %d" % (cur["sector"], cur["camera"], cur["ccd"])
                batch_server.cut_moving(self.con, raw, {"name": name, "row": cur["first"], "column": x + self.columns[0], "step": self.a.step}, self.rng)
            cur["tile"] += 1
        if good.sum() < LEAST_BINS or cur["tile"] >= len(columns):
            del bins
            self.put("moving-band", None)
            for name in ("band.npy", "times.npy"):
                os.remove(os.path.join(self.folder, name))
        else:
            self.put("moving-band", cur)

    def step(self):
        """one piece of work; returns the seconds to wait before the next one, or None when the plan is done"""
        if B.keep_found(self.con):
            return 0
        if self.get("moving-band"):
            if self.waiting() >= self.a.ahead:
                return 60
            self.cut_tile()
            return 0
        last = self.get("moving-read") or 0
        if time.time() - last < self.a.every * 3600:
            return 60
        if not self.read_band():
            return None
        self.put("moving-read", time.time())  # after the band is read: a failed read is tried again soon
        return 0


def watch(a):
    import batch_server
    from keep_on import keep_on
    os.makedirs(a.folder, exist_ok=True)
    feed = Feed(batch_server.db(a.db, True), a.folder, a)

    def step():
        try:
            wait = feed.step()
        except ValueError as e:  # an image is not what it should be: try again later
            print("skipped: %s" % str(e)[:100], flush=True)
            return 600
        if wait is None:
            print("every field of the plan is read", flush=True)
            return 3600
        return wait

    keep_on(feed.con, step, pause=600)  # the archive is away, or the database is busy


def check():
    import tempfile

    import batch_server
    ecliptic, galactic = latitudes(270.0, 66.5607)  # the north pole of the ecliptic
    assert abs(ecliptic - 90) < 0.01 and abs(galactic - 29.81) < 0.05, (ecliptic, galactic)
    assert abs(latitudes(266.405, -28.936)[1]) < 0.05 and abs(latitudes(0.0, 0.0)[0]) < 1e-9  # the center of the Milky Way, the equinox
    assert starts(2048) == list(range(0, 1921, 192)) and starts(52) == [0] and tile_size(216) == TILE and tile_size(300) == TILE - OVERLAP
    fake = I.vector_archive(2100)  # 10 minutes an image: 18 in a bin of three hours, image 100 flagged
    keys = I.image_keys(fake, 90, 3, 2)
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "band.npy")
        times = band(fake, keys, 4, 14, path, (2, 49), threads=2)
        got = np.load(path)
        assert got.shape == (len(times), 14, 48) and np.isfinite(times).sum() >= 115
        direct = [np.frombuffer(fake.files[k][I.headers(fake, k)[2]:], ">f4")[:24 * 52].reshape(24, 52)[4:18, 2:50] for k in keys[90:108] if k != keys[100]]
        assert np.allclose(got[5], np.mean(direct, 0), atol=1e-3), "bin 5 is the mean of its 17 good images"
        # the whole loop on a small CCD: one field, one band, one tile, one stack in the database
        a = argparse.Namespace(sectors=(90, 90), ahead=2, every=0.0, modes=3, vmax=1.0, vmin=0.5, step=0.25)
        con = batch_server.db(os.path.join(folder, "sky.db"), True)
        feed = Feed(con, folder, a, fake, lambda header: (270.0, 66.5607), (2, 49), 24)
        global LEAST_BINS
        keep, LEAST_BINS = LEAST_BINS, 20
        try:
            real = one_header
            globals()["one_header"] = lambda archive, sector, camera, chip: "x" if (camera, chip) == (3, 2) else ""
            for _ in range(8):
                if feed.step() is None:
                    break
        finally:
            LEAST_BINS = keep
            globals()["one_header"] = real
        rows = con.execute("select hash, raw from batch where version = 4").fetchall()
        assert len(rows) == 1 and feed.get("moving-band") is None and feed.get("moving-plan") == [] and not os.path.exists(path)
        about = json.loads(con.execute("select value from state where key = ?", ("moving:" + rows[0][0],)).fetchone()[0])
        assert about == {"name": "sector 90, camera 3, CCD 2", "row": 0, "column": 2, "step": 0.25}, about
        # two miners agree: the paths are kept and the files dropped
        body = M.run(rows[0][1])
        for miner in ("a", "b"):
            con.execute("insert into result values (?, ?, ?, ?, 0, '', '', '')", (rows[0][0], miner, batch_server.hashlib.sha256(body).hexdigest(), body))
        batch_server.agree(con, rows[0][0])
        assert B.keep_found(con) == 1 and B.keep_found(con) == 0
        assert con.execute("select length(raw), state from batch").fetchone() == (0, "agreed")
        assert "found" in json.loads(con.execute("select value from state where key = ?", ("moving:" + rows[0][0],)).fetchone()[0])
        m = batch_server.moving(con, least=-1e9)  # what the page of the site reads
        assert (m["stacks"], m["agreed"], m["waiting"], m["fields_left"], len(m["candidates"])) == (1, 1, 0, 0, 1), m
        assert m["candidates"][0][5] == about["name"] and batch_server.moving(con, least=1e9)["candidates"] == []
        con.close()
    print("moving_feed: self-check ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", nargs="?", choices=("watch", "plan"))
    ap.add_argument("db", nargs="?")
    ap.add_argument("folder", nargs="?")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--sectors", type=int, nargs=2, default=(1, 26), metavar=("FIRST", "LAST"))
    ap.add_argument("--ahead", type=int, default=4, help="stacks that may wait for miners")
    ap.add_argument("--every", type=float, default=6.0, help="hours between two bands read from the archive")
    ap.add_argument("--modes", type=int, default=20, help="time patterns removed from a tile of 256 pixels")
    ap.add_argument("--vmax", type=float, default=6.0)
    ap.add_argument("--vmin", type=float, default=1.0)
    ap.add_argument("--step", type=float, default=0.05)
    a = ap.parse_args()
    if a.check:
        check()
    elif a.command == "watch" and a.db and a.folder:
        watch(a)
    elif a.command == "plan" and a.db:
        import batch_server
        feed = Feed(batch_server.db(a.db, True), "", a)
        todo = feed.get("moving-plan")
        if todo is None:
            todo = plan(feed.archive, *a.sectors)
            feed.put("moving-plan", todo)
        for galactic, sector, camera, chip in todo:
            print("sector %3d camera %d CCD %d, %5.1f degrees from the plane of the Milky Way" % (sector, camera, chip, galactic))
        print("%d field(s) left" % len(todo), file=sys.stderr)
    else:
        ap.error("see the usage lines at the top of the file")
