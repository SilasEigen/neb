"""The eclipsing binaries and orbits of Gaia DR4 within a few arcsec of a star, read from the bulk files of ESA.

Gaia DR4 (December 2026) is not on VizieR yet, and the TAP service of the Gaia archive does not always answer. The
bulk files are one Parquet file per region of the sky, ordered by source_id. Each table is read with HTTP Range
requests: the footer of the file of the region, then the one row group whose source_id range holds the star.

The stars come from Gaia DR3 (the stars of pixel_test.gaia_stars within `radius`), and Gaia DR3 to DR4 goes through
the DR3 neighbourhood table of DR4: a few percent of the sources changed their source_id between the two releases.

    python gaia_dr4.py RA DEC       what DR4 lists within 8 arcsec
    python gaia_dr4.py --check      a known eclipsing binary found (network), the region of a source (no network)
"""
import io
import math
import os
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tf_common as T  # noqa: E402

CDN = "https://cdn.gea.esac.esa.int/Gaia/gdr4/"
NEIGHBOURHOOD = "Cross_match/Dr3Neighbourhood"
# name: (folder, columns read, the text of a row, or None to leave the row out)
TABLES = {
    "Gaia DR4 eclipsing binaries": ("Variability/VariEclipsingBinary", ["source_id", "frequency"],
                                    lambda r: "%d (%.4f d)" % (r["source_id"], 1.0 / r["frequency"]) if r["frequency"] else "%d" % r["source_id"]),
    "Gaia DR4 two-body orbits": ("Non-single_stars/NssTwoBodyOrbit", ["source_id", "solution_type", "period"],
                                 lambda r: "%d (%s, %.4f d)" % (r["source_id"], r["solution_type"], r["period"] or 0)),
    "Gaia DR4 eclipsing class": ("Variability/VariClassifierResult", ["source_id", "classifier_best_class_name", "classifier_best_class_prob"],
                                 lambda r: "%d (ECL %.2f)" % (r["source_id"], r["classifier_best_class_prob"] or 0) if r["classifier_best_class_name"] == "ECL" else None),
}
_files = {}  # folder: {region: [(path, size)]}, read once


def _get(url, first=None, last=None):
    head = dict(T.UA) | ({"Range": "bytes=%d-%d" % (first, last)} if first is not None else {})
    return urllib.request.urlopen(urllib.request.Request(url, headers=head), timeout=120).read()


class _Remote(io.RawIOBase):
    """a file of the CDN read in pieces, for pyarrow"""

    def __init__(self, url, size):
        self.url, self.size, self.pos = url, size, 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset if whence == 0 else self.pos + offset if whence == 1 else self.size + offset
        return self.pos

    def readinto(self, buf):
        n = min(len(buf), self.size - self.pos)
        if n <= 0:
            return 0
        b = _get(self.url, self.pos, self.pos + n - 1)
        buf[:len(b)] = b
        self.pos += len(b)
        return len(b)


def files(folder):
    """the files of a table by region, from its list of file sizes"""
    if folder not in _files:
        out = {}
        for line in _get(CDN + folder + "/_data_file_sizes.txt").decode().splitlines():
            path, size = line.split("\t")
            out.setdefault(path.split("region=")[1].split("/")[0], []).append((path[2:], int(size)))
        _files[folder] = out
    return _files[folder]


def region(source_id, regions):
    """the region of a source: the HEALPix level 12 pixel of its source_id as a base tile (0 to B) and one digit of 0 to
    3 per level, cut to the longest name that has a file; None when no file holds that part of the sky"""
    hp = source_id >> 35
    name = "0123456789AB"[hp >> 24] + "".join("0123"[(hp & 0xFFFFFF) >> (2 * k) & 3] for k in range(11, -1, -1))
    return next((name[:n] for n in range(len(name), 0, -1) if name[:n] in regions), None)


def rows(folder, ids, columns, key="source_id"):
    """the rows of a table whose `key` is one of `ids`"""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    found, regions = [], files(folder)
    for sid in ids:
        for path, size in regions.get(region(sid, regions), []):
            f = pq.ParquetFile(_Remote(CDN + folder + "/" + path, size))
            k = f.schema_arrow.names.index(key)
            for i in range(f.num_row_groups):
                st = f.metadata.row_group(i).column(k).statistics
                if st is not None and st.has_min_max and not st.min <= sid <= st.max:
                    continue
                t = f.read_row_group(i, columns=columns)
                found += t.filter(pc.equal(t[key], sid)).to_pylist()
    return found


def dr4_ids(dr3_ids):
    """the DR4 source_id of each DR3 source, by the probable matches of the DR3 neighbourhood table"""
    got = rows(NEIGHBOURHOOD, dr3_ids, ["source_id", "dr3_source_id", "probable_match"], key="dr3_source_id")
    out = {r["source_id"] for r in got if r["probable_match"]}
    return sorted(out | {s for s in dr3_ids if s not in {r["dr3_source_id"] for r in got if r["probable_match"]}})


def listed(ra, dec, radius=8.0, stars=None):
    """{name: rows} of each DR4 table for the Gaia stars within `radius` arcsec; raises when a service does not answer"""
    import pixel_test
    stars = pixel_test.gaia_stars(ra, dec) if stars is None else stars
    if not stars:  # the star itself is always there: nothing means no answer
        raise IOError("no Gaia DR3 stars")
    near = [int(s[0]) for s in stars if 3600.0 * math.hypot((s[1] - float(ra)) * math.cos(math.radians(float(dec))), s[2] - float(dec)) <= radius]
    ids = dr4_ids(near) if near else []
    out = {}
    for name, (folder, columns, text) in TABLES.items():
        out[name] = [x for x in (text(r) for r in rows(folder, ids, columns)) if x]
    return out


def check_offline():
    """the region of a source against a list of regions, and pyarrow present: what the search needs to read DR4"""
    import pyarrow.parquet  # noqa: F401
    # 4518328655090595456: base tile 7, then 3 1 1 2 2 0 ... in base 4
    regions = {"7": [], "73": [], "731": [], "7311": [], "7312": []}
    assert region(4518328655090595456, regions) == "7311", region(4518328655090595456, regions)
    assert region(4518328655090595456, {"8": []}) is None
    return True


def check():
    check_offline()
    # a known eclipsing binary (VSX, 0.9181 d) and its Gaia DR3 position
    got = listed(282.219813616, 18.91448377615, stars=[("4518328655090595456", 282.219813616, 18.91448377615, 15.7)])
    assert got["Gaia DR4 eclipsing binaries"] == ["4518328655090595456 (0.9181 d)"], got
    assert got["Gaia DR4 eclipsing class"] and got["Gaia DR4 eclipsing class"][0].startswith("4518328655090595456 (ECL"), got
    print("ok: region of a source, a known eclipsing binary found in DR4")


if __name__ == "__main__":
    if sys.argv[1:] == ["--check"]:
        check()
    else:
        for name, found in listed(float(sys.argv[1]), float(sys.argv[2])).items():
            print("%-30s %s" % (name, found or "nothing"))
