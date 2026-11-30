"""What the batch server does for version 3 (spec/sky-search.md section 24): it lists the full-frame images of a
camera CCD, reads the coordinates of one of them, finds the faint stars of each strip of rows in the TESS Input
Catalog, and cuts one batch per strip. It never reads the pixels: the miners do.

A strip is 15 rows: the stars whose aperture center is on its 7 middle rows, and 4 rows above and below for their
background. The science pixels of a CCD are rows 0 to 2047 and columns 44 to 2091.
"""
import json
import time
import urllib.parse
import urllib.request

import numpy as np

import images as I

ROWS = 15  # rows of a strip
CENTER = ROWS - 2 * I.RING[1]  # rows whose stars a strip measures: 7
SCIENCE_ROWS = 2048
COLUMNS = (44, 2091)  # first and last science column
FAINT = (13.5, 16.0)  # TESS magnitudes of the stars measured
SEGMENT = 128  # columns of the strip in one question to the catalog
PAD = 0.01  # degrees added around each box
MAST = "https://mast.stsci.edu/api/v0/invoke"


def ccd(archive, sector, camera, chip):
    """(keys, header of the middle image as text) of one camera CCD in a sector: the server keeps the count and the
    hash of the keys, and the coordinates of the middle image"""
    keys = I.image_keys(archive, sector, camera, chip)
    if not keys:
        return keys, ""
    key = keys[len(keys) // 2]
    raw = archive.range(key, 0, I.HEAD - 1, True)
    _, at = I.A.header(raw, 0)
    _, end = I.A.header(raw, at)
    return keys, raw[at:end].decode("ascii", "replace")


def tic(ra0, ra1, dec0, dec1):
    """the faint stars of the TESS Input Catalog in a box of RA and Dec, degrees: (TIC, Gaia, RA, Dec, Tmag)"""
    req = {"service": "Mast.Catalogs.Filtered.Tic", "format": "json", "pagesize": 50000,
           "params": {"columns": "ID,GAIA,ra,dec,Tmag", "filters": [
               {"paramName": "Tmag", "values": [{"min": FAINT[0], "max": FAINT[1]}]},
               {"paramName": "ra", "values": [{"min": ra0, "max": ra1}]},
               {"paramName": "dec", "values": [{"min": dec0, "max": dec1}]}]}}
    body = urllib.parse.urlencode({"request": json.dumps(req)}).encode()
    for attempt in range(4):
        try:
            rows = json.loads(urllib.request.urlopen(urllib.request.Request(MAST, body, {"user-agent": "neb-sky"}), timeout=300).read())["data"]
            return [(int(r["ID"]), str(r.get("GAIA") or ""), float(r["ra"]), float(r["dec"]), float(r["Tmag"])) for r in rows]
        except (OSError, ValueError, KeyError):
            time.sleep(10 * (attempt + 1))
    raise OSError("the TESS Input Catalog does not answer")


def stars(header, first):
    """the faint stars whose aperture center falls on the middle rows of the strip that starts at row `first`:
    (column, row, TIC, Gaia, RA, Dec, Tmag), at most MOST_STARS, the brightest first"""
    from astropy.io import fits
    from astropy.wcs import WCS
    w = WCS(fits.Header.fromstring(header))
    lo, hi = first + I.RING[1], first + I.RING[1] + CENTER  # rows of the centers: lo <= row < hi
    found = {}
    # the strip is long and thin and lies at an angle on the sky: one box around all of it would hold far more stars
    # than the strip, so the catalog is asked piece by piece, SEGMENT columns at a time
    for c0 in range(COLUMNS[0], COLUMNS[1] + 1, SEGMENT):
        xs = np.linspace(c0 - 0.5, min(c0 + SEGMENT, COLUMNS[1] + 1) - 0.5, 4)
        sky = w.all_pix2world(np.array([(x, y) for x in xs for y in (lo - 0.5, hi - 0.5)]), 0)
        ra, dec = sky[:, 0], sky[:, 1]
        boxes = [(ra.min() - PAD, ra.max() + PAD)]
        if ra.max() - ra.min() > 180:  # the piece crosses RA 0
            boxes = [(0.0, ra[ra < 180].max() + PAD), (ra[ra >= 180].min() - PAD, 360.0)]
        for a, b in boxes:
            for row in tic(a, b, dec.min() - PAD, dec.max() + PAD):
                found[row[0]] = row
    if not found:
        return []
    rows = list(found.values())
    pix = w.all_world2pix(np.array([[r[2], r[3]] for r in rows]), 0)
    out = []
    for (x, y), r in zip(pix, rows):
        c, rr = int(np.rint(x)), int(np.rint(y))
        if lo <= rr < hi and COLUMNS[0] + I.RING[1] <= c <= COLUMNS[1] - I.RING[1]:
            out.append((c, rr) + r)
    out.sort(key=lambda s: s[6])
    return out[:I.MOST_STARS]


def strips_of(sector):
    """the strips of a sector, in order: (camera, CCD, first row)"""
    return [(cam, chip, first) for cam in range(1, 5) for chip in range(1, 5) for first in range(0, SCIENCE_ROWS - ROWS + 1, CENTER)]
