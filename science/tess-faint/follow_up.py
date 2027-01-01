"""Follow-up of one call that the pixel test left on its star: the depth of the dip in the light curve kept by the
hunt, the same dip in every other TESS sector that observed the star, and the catalogs that list the star.

    python follow_up.py 2099445748765925760     ->  results/follow-up-<gaia>.json

Depth: median outside the dip minus median inside, at the ephemeris of the hunt, for all events, the odd ones, the
even ones, and at half a period (a secondary eclipse). Sectors: for each sector, an 11 x 11 pixel cutout, the sum
of the 3 x 3 pixels on the star, and the best period within 2% of the hunt's; the depth is that of the raw sum, so
it is diluted by the sky and the neighbors. Catalogs: VizieR tables within 8 arcsec, the eclipsing binaries and
orbits of Gaia DR4 within 8 arcsec (gaia_dr4.py), the TESS objects of interest of the NASA Exoplanet Archive by TIC
number, and the variables of VSX within 4 arcmin at the same period.
"""
import csv
import io
import json
import os
import sys
import urllib.parse
import urllib.request
import zipfile

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tf_common as T  # noqa: E402
from pixel_test import frames  # noqa: E402

# name, VizieR tables (one query each): the orbits of Gaia DR3 are split by type of solution
CATALOGS = (("Gaia DR3 eclipsing binaries", "I/358/veb"), ("Gaia DR3 two-body orbits", "I/357/tbooc I/357/tboeb I/357/tbosb1 I/357/tbosb2"),
            ("Gaia DR3 variable classes", "I/358/vclassre"),
            ("ASAS-SN variables", "II/366/catv2021"), ("ZTF periodic variables", "J/ApJS/249/18"), ("ATLAS variables", "J/AJ/156/241"),
            ("Catalina periodic variables", "J/ApJS/213/9"), ("TESS eclipsing binaries", "J/ApJS/258/16"), ("VSX", "B/vsx/vsx"))


def get(url, timeout=240):
    return urllib.request.urlopen(urllib.request.Request(url, headers=T.UA), timeout=timeout).read()


def depth(t, flat, period, t0, dur, shift=0.0, parity=None):
    """(depth, error, points inside) of the dip at t0 + shift, from medians; `parity` keeps the odd or the even events"""
    d = np.mod(t - t0 - shift + 0.5 * period, period) - 0.5 * period
    keep = np.ones(len(t), bool) if parity is None else (np.round((t - t0) / period).astype(int) % 2 == parity)
    inside, outside = keep & (np.abs(d) < 0.35 * dur), keep & (np.abs(d) > 0.7 * dur) & (np.abs(d) < 2.5 * dur)
    a, b = flat[inside], flat[outside]
    err = 1.2533 * np.sqrt(a.var() / len(a) + b.var() / len(b))
    return round(float(np.median(b) - np.median(a)), 5), round(float(err), 5), int(inside.sum())


def sectors(ra, dec, period, dur):
    """per sector: cadence, points, best period near `period`, raw depth and its ratio to the scatter of the phase bins"""
    z = zipfile.ZipFile(io.BytesIO(get("https://mast.stsci.edu/tesscut/api/v0.1/astrocut?ra=%s&dec=%s&y=11&x=11&units=px" % (ra, dec), 900)))
    out = []
    for name in sorted(z.namelist()):
        h = fits.open(io.BytesIO(z.read(name)))
        row = {"sector": int(h[0].header["SECTOR"])}
        t, f = frames(h)
        tx, ty = WCS(h[2].header).all_world2pix([[float(ra), float(dec)]], 0)[0]
        ix, iy = int(round(tx)), int(round(ty))
        flux = f[:, max(iy - 1, 0):iy + 2, max(ix - 1, 0):ix + 2].sum(axis=(1, 2)) if len(t) else np.array([])
        if len(t) < 500 or np.median(flux) <= 0:
            out.append(row | {"points": len(t)})
            continue
        flat, best = T.flatten(t, flux / np.median(flux)), (0.0, 0.0, None)
        for p in np.arange(0.98 * period, 1.02 * period, 0.00005):
            bins = int(p / dur * 2)
            k = (np.mod(t - t[0], p) / p * bins).astype(int)
            n = np.bincount(k, minlength=bins)
            mean = np.where(n > 3, np.bincount(k, weights=flat, minlength=bins) / np.maximum(n, 1), 0.0)
            if -mean.min() > best[0]:
                best = (float(-mean.min()), float(p), mean)
        scatter = 1.4826 * np.median(np.abs(best[2] - np.median(best[2])))
        out.append(row | {"points": len(t), "cadence_min": round(float(np.median(np.diff(t))) * 1440), "period": round(best[1], 4),
                          "depth": round(best[0], 4), "depth_over_scatter": round(float(best[0] / scatter), 1) if scatter > 0 else None})
    return out


def vsx_rows(text):
    """the objects of a VSX api.list answer: an empty field comes back as {"VSXObjects": []}, a field with stars as
    {"VSXObjects": {"VSXObject": [...]}}."""
    objs = json.loads(text).get("VSXObjects") or {}
    rows = objs.get("VSXObject") if isinstance(objs, dict) else None
    return [rows] if isinstance(rows, dict) else rows or []


def neighbours(ra, dec, period, radius=240.0):
    """the variable stars of VSX within `radius` arcsec whose period is `period`, its half or its double within 1%, as
    "name (period d, separation\")": a bright eclipsing binary leaks into the light curves of stars two arcminutes away
    (a TESS pixel is 21 arcsec). Read from the AAVSO, which also answers when VizieR does not."""
    q = "https://www.aavso.org/vsx/index.php?view=api.list&ra=%.6f&dec=%.6f&radius=%.6f&format=json" % (float(ra), float(dec), radius / 3600)
    rows = vsx_rows(get(q, 120))
    out = []
    for o in rows:
        try:
            p, a, d = float(o["Period"]), float(o["RA2000"]), float(o["Declination2000"])
        except (KeyError, TypeError, ValueError):
            continue
        if any(abs(p / m - period) < 0.01 * period for m in (0.5, 1.0, 2.0)):
            sep = 3600.0 * np.hypot((a - float(ra)) * np.cos(np.radians(float(dec))), d - float(dec))
            out.append('%s (%s d, %.0f")' % (o.get("Name", "?"), o["Period"], sep))
    return out


def catalogs(ra, dec, tic, period=None):
    """the rows of each catalog within 8 arcsec, the TESS objects of interest of this TIC, and with `period` the
    variables of VSX nearby at that period; raises when a service does not answer"""
    found = {"VSX, same period nearby": neighbours(ra, dec, period)} if period else {}
    tables = [table for _, names in CATALOGS for table in names.split()]  # one question for all: a mirror takes up to 30 s
    q = "-source=%s&-c=%s%%20%s%s&-c.rs=8&-out.max=5" % (",".join(tables), ra, "%2B" if float(dec) >= 0 else "", dec)
    rows = T.vizier(q, read=lambda text: T.vizier_tables(text, tables))
    found.update({name: [row for table in names.split() for row in rows[table]] for name, names in CATALOGS})
    import gaia_dr4
    found.update(gaia_dr4.listed(ra, dec))
    toi = get("https://exoplanetarchive.ipac.caltech.edu/TAP/sync?format=csv&query=" + urllib.parse.quote("select toi,tfopwg_disp,pl_orbper from toi where tid = %s" % tic))
    found["TESS objects of interest"] = toi.decode().strip().splitlines()[1:]
    return found


def main():
    gaia = sys.argv[1]
    r = [x for x in csv.DictReader(open(os.path.join(T.RES, "hunt-faint.csv"))) if x["gaia"] == gaia][0]
    period, t0, dur = float(r["real_period"]), float(r["real_t0"]), float(r["real_dur_h"]) / 24.0
    z = np.load(os.path.join(T.DATA, "lc", gaia + ".npz"))
    t, flat = z["t"].astype(float), 1.0 + T.flatten(z["t"].astype(float), z["f"].astype(float))
    out = {"gaia": gaia, "tic": r["tic"], "tmag": r["tmag"], "ra": r["ra"], "dec": r["dec"], "period": period, "t0": t0, "dur_h": dur * 24,
           "depth": dict(zip(("all", "odd", "even", "half_period"), (depth(t, flat, period, t0, dur), depth(t, flat, period, t0, dur, parity=1),
                                                                   depth(t, flat, period, t0, dur, parity=0), depth(t, flat, period, t0, dur, shift=0.5 * period)))),
           "sectors": sectors(r["ra"], r["dec"], period, dur), "catalogs": catalogs(r["ra"], r["dec"], r["tic"], period)}
    with open(os.path.join(T.RES, "follow-up-%s.json" % gaia), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out["depth"]))
    for s in out["sectors"]:
        print(s)
    for name, rows in out["catalogs"].items():
        print("%-28s %s" % (name, rows or "nothing"))


if __name__ == "__main__":
    main()
