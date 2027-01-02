"""The batch server of the sky search (spec/sky-search.md).

    python batch_server.py serve DB [--port 8787] [--host 127.0.0.1] [--cert PEM --key PEM] [--behind-proxy]
    python batch_server.py watch DB [--pace 2] [--pixel-every 60] [--page 25] [--ahead 50] [--size 64] [--every 6] [--feed FILE]
    python batch_server.py sort DB [--pixel-every 60]
    python batch_server.py ingest DB --fields 4 [--per 50] [--size 64] [--pace 2] [--list]
    python batch_server.py ingest DB --strip SECTOR CAMERA CCD FIRST_ROW [--limit N]
    python batch_server.py settle DB
    python batch_server.py sift DB
    python batch_server.py status DB

DB is one SQLite file. Three processes share it: `serve` talks to the miners, `watch` reads the archive and cuts
batches, `sort` runs the tests on the agreed ones.

`watch` lists the sectors of the TESS-Gaia light curves in the public MAST bucket, the newest first, and walks each
one file by file, at most `pace` files per second (153 KB each). It turns each light curve of a faint star into
hourly integers (prepare.py) and cuts batches. It stops reading while `ahead` batches wait for miners, and looks for
new sectors every `every` hours. It also stops while `waiting` batches wait for their second miner: a miner alone would
fill the disk with answers nobody confirms. After each `page` files it settles the disputed batches. It rewrites `feed`,
the file the page of the site reads, at most once a minute.
`sort` runs the detection tests on the agreed batches, one after the other (sift.py). The pixel test downloads about
10 MB of images per signal, so it runs from a queue, the strongest signal first, one every `pixel-every` seconds.
`watch` and `sort` run for weeks: when the archive is away or the database is busy they wait a minute and go on.
`ingest` reads a few random places of one sector instead: for tests.

A tenth of the light curves go in a second time with the flux flipped: what noise alone gives. For a few light
curves of each batch the server computes the entries itself and keeps them: a result that differs on one of
those is refused. A batch is agreed when two miners return the same result file. Two different files make it
disputed, and the server computes the right one. A miner is known by the NEB address it gives, or by its network
address: one person can pose as two, so the entries the server computed itself are the check that counts.

Batches of version 4, stacks of images searched for moving objects, come from `moving_batch.py --ingest DB CUBE`.
`serve` hands them out and checks their results, and `settle` runs a disputed one itself.
Batches of version 5, lists of files searched for short brightenings, come from `pulse_feed.py watch DB`.
"""
import argparse
import hashlib
import json
import os
import random
import re
import sqlite3
import ssl
import sys
import threading
import time
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlparse

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tess-faint"))
import archive as A  # noqa: E402
import images as I  # noqa: E402
import moving_ref as M  # noqa: E402
import sky_ref as S  # noqa: E402
from keep_on import keep_on  # noqa: E402

SCHEMA = """
create table if not exists batch (hash text primary key, raw blob, made real, state text default 'open', answer text,
                                  sifted integer default 0, version integer default 1, flat blob, flat_result blob,
                                  audited integer default 0);
create table if not exists curve (batch text, idx integer, gaia text, tic text, ra real, dec real, tmag real,
                                  start real, flipped integer, known blob, sector integer, scale real, key text,
                                  status integer, primary key (batch, idx));
create table if not exists result (batch text, miner text, hash text, raw blob, at real, software text,
                                   device text, address text, primary key (batch, miner));
create table if not exists refused (miner text, batch text, why text, at real);
create table if not exists signal (batch text, idx integer, gaia text, sector integer, flipped integer, period real,
                                   t0 real, dur_h real, n integer, depth_ppm integer, mes real, detected integer,
                                   verdict text, detail text, at real, primary key (batch, idx));
create table if not exists state (key text primary key, value text);
create index if not exists curve_gaia on curve (gaia, sector);
create index if not exists refused_miner on refused (miner, at);
create index if not exists result_at on result (at);
"""
# columns of version 2 (in SCHEMA above), added to a database made before it: the version of a batch, the slots and entries of an
# agreed batch of version 2 written as version 1 (what sift.py reads), and for each light curve its key and status
COLUMNS = (("batch", "version", "integer default 1"), ("batch", "flat", "blob"), ("batch", "flat_result", "blob"), ("batch", "audited", "integer default 0"),
           ("curve", "key", "text"), ("curve", "status", "integer"))
# the columns the busy queries read, so they skip the rows and their blobs; made after COLUMNS, which they use. On a large
# database they take minutes to build: build them with the services stopped
INDEXES = """
create index if not exists batch_state on batch (state, sifted, version);
create index if not exists batch_seen on batch (hash, state);
create index if not exists result_seen on result (at, miner, batch);
create index if not exists curve_searched on curve (batch, flipped, status) where flipped = 0 and coalesce(status, 0) = 0;
"""
SEARCHED = "coalesce(c.status, 0) = 0"  # a light curve that was read and searched (status of version 2, null in version 1)
ARCHIVE = "mast/hlsp/tglc/"
KNOWN = 3  # light curves of a batch whose entries the server computes before the batch leaves
SPOT = 8  # entries of each result checked one by one with the plain score
TEXT = 64  # longest value of a text field
MOST_RESULTS = 4  # results kept for one batch
MOST_REFUSALS = 5  # refusals in a day before a miner is turned away
PER_MINUTE = 30  # requests of one network address
MOST_BYTES = max(44 + I.MOST_STARS * (A.HEAD.size + 1024 + S.KEEP * 16), 44 + 40 * M.MAX_SPEEDS**2,
                 44 + A.MOST_ITEMS * (A.HEAD.size + S.PULSE_GRID.max_slots + S.KEEP * 16))  # longest result file read, of any version


def db(path, create=False):
    con = sqlite3.connect(path, timeout=30)
    if create:
        con.executescript(SCHEMA)
        con.execute("pragma journal_mode=wal")
        for table, column, kind in COLUMNS:
            if column not in [r[1] for r in con.execute("pragma table_info(%s)" % table)]:
                con.execute("alter table %s add column %s %s" % (table, column, kind))
        con.executescript(INDEXES)
    return con


def entries(result, i):
    """the 512 bytes of light curve `i` in a result file"""
    return result[44 + i * S.KEEP * 16:44 + (i + 1) * S.KEEP * 16]


def flip(x):
    """the light curve with the flux flipped; no data stays no data"""
    return np.where(x == S.NO_DATA, S.NO_DATA, -x.astype(np.int16)).astype(np.int8)


def cut(con, rows, rng):
    """one batch from the rows read so far, in a random order"""
    order = rng.permutation(len(rows))
    raw = S.write_batch([rows[i][1] for i in order])
    h = S.blake3(raw).hex()
    known = set(rng.choice(len(rows), min(KNOWN, len(rows)), replace=False).tolist())
    con.execute("insert into batch (hash, raw, made) values (?, ?, ?)", (h, raw, time.time()))
    for idx, i in enumerate(order):
        r, x, start, flipped, sector, scale = rows[i]
        answer = b"".join(S.struct.pack("<QIHBB", *(int(v) for v in e), 0) for e in S.search(x)) if idx in known else None
        con.execute("insert into curve (batch, idx, gaia, tic, ra, dec, tmag, start, flipped, known, sector, scale) values (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (h, idx, r["gaia"], str(r["tic"]), r["ra"], r["dec"], r["tmag"], start, flipped, answer, sector, scale))
    con.commit()
    print("batch %s: %d light curves, %d bytes" % (h[:12], len(rows), len(raw)), flush=True)
    rows.clear()


def cut_list(con, keys, rng, get=None):
    """one batch of version 2 from archive keys: a tenth go in twice, the second time flipped. The server reads the
    files of KNOWN items itself and keeps their records: a result that differs on one of them is refused."""
    get = get or A.fetch
    items = [(k, False) for k in keys] + [(k, True) for k in keys if rng.random() < 0.1]
    items = [items[i] for i in rng.permutation(len(items))]
    raw = A.write_list(items)
    h = S.blake3(raw).hex()
    known = {}
    for idx in rng.choice(len(items), min(KNOWN, len(items)), replace=False).tolist():
        try:
            known[idx] = A.record(get(items[idx][0]), items[idx][1])
        except Exception as e:  # the archive may be away: this item is then not one the server knows
            print("known item skipped: %s" % str(e)[:60], flush=True)
    con.execute("insert into batch (hash, raw, made, version) values (?, ?, ?, 2)", (h, raw, time.time()))
    for idx, (key, flipped) in enumerate(items):
        con.execute("insert into curve (batch, idx, gaia, flipped, known, sector, key, status) values (?, ?, ?, ?, ?, ?, ?, -1)",
                    (h, idx, re.search(r"gaiaid-(\d+)", key).group(1), int(flipped), known.get(idx), int(re.search(r"/s(\d{4})/", key).group(1)), key))
    con.commit()
    print("batch %s: %d keys, version 2" % (h[:12], len(items)), flush=True)
    return h


def cut_moving(con, raw, about, rng):
    """one batch of version 4 from its file (moving_batch.py): the server computes KNOWN pairs of speeds itself and
    keeps them, and a result that differs on one of them is refused. `about` is what reads the result later: where
    the stack is in the sky and the step between two speeds. sift.py has nothing to do with these batches."""
    h = S.blake3(raw).hex()
    stack = M.read_batch(raw)
    pairs = stack[2].shape[1] ** 2
    con.execute("insert into batch (hash, raw, made, version, sifted) values (?, ?, ?, 4, 1)", (h, raw, time.time()))
    for p in rng.choice(pairs, min(KNOWN, pairs), replace=False).tolist():
        con.execute("insert into curve (batch, idx, known) values (?, ?, ?)",
                    (h, p, S.struct.pack("<5q", *M.pair(*stack, *divmod(p, stack[2].shape[1])))))
    con.execute("insert or replace into state values (?, ?)", ("moving:" + h, json.dumps(about)))
    con.commit()
    print("batch %s: %d images of %d x %d pixels, %d pairs of speeds, version 4" % (h[:12], *stack[0].shape, pairs), flush=True)
    return h


def flatten(con, batch, body, version=2):
    """an agreed batch of version 2 or 3 written as version 1 for sift.py, and what the records say of each light curve
    (version 3 records carry no TIC or position: the server took them from the catalog when it cut the batch)"""
    _, recs = A.read_result(body) if version == 2 else I.read_result(body)
    flat = S.write_batch([r["slots"] for r in recs])
    entries = b"".join(r["bytes"][-S.KEEP * 16:] for r in recs)
    con.execute("update batch set flat = ?, flat_result = ? where hash = ?",
                (flat, S.struct.pack("<4sHH32sI", S.RESULT_MAGIC, S.VERSION, 0, S.blake3(flat), len(recs)) + entries, batch))
    if version == 3:
        con.executemany("update curve set start = ?, scale = ?, status = ? where batch = ? and idx = ?",
                        [(r["start"], r["scale"], r["status"], batch, i) for i, r in enumerate(recs)])
        return
    con.executemany("update curve set tic = ?, ra = ?, dec = ?, tmag = ?, start = ?, scale = ?, status = ? where batch = ? and idx = ?",
                    [(str(r["tic"]), r["ra"], r["dec"], r["tmag"], r["start"], r["scale"], r["status"], batch, i) for i, r in enumerate(recs)])


def cut_strip(con, sector, camera, chip, first, keys, found, rng):
    """one batch of version 3: the strip of rows from `first` of one camera CCD, and its stars (strips.stars); a
    tenth of them go in twice, the second time flipped"""
    import strips as T
    items = [(s, False) for s in found] + [(s, True) for s in found if rng.random() < 0.1]
    items = [items[i] for i in rng.permutation(len(items))][:I.MOST_STARS]
    raw = I.write_strip(sector, camera, chip, keys, first, T.ROWS, [(s[0], s[1], fl) for s, fl in items])
    h = S.blake3(raw).hex()
    con.execute("insert into batch (hash, raw, made, version) values (?, ?, ?, 3)", (h, raw, time.time()))
    for idx, (s, flipped) in enumerate(items):
        c, r, ticid, gaia, ra, dec, tmag = s
        con.execute("insert into curve (batch, idx, gaia, tic, ra, dec, tmag, flipped, sector, key, status) values (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, -1)",
                    (h, idx, gaia, str(ticid), ra, dec, tmag, int(flipped), sector, "s%04d-%d-%d:%d,%d" % (sector, camera, chip, c, r)))
    con.commit()
    print("batch %s: %d stars, sector %d camera %d CCD %d rows %d+, version 3" % (h[:12], len(items), sector, camera, chip, first), flush=True)
    return h


SETTLED = 2  # the newest sectors of the archive are still filling: a strip cut there names images that change later


def retire_stale(con, archive=None):
    """retires the open batches of version 3 whose CCD the archive no longer lists as it did when the strip was cut:
    the count and the hash of the images are in the batch, so no miner can run it any more. Returns how many."""
    archive, n = archive or I.Archive(), 0
    for h, raw in con.execute("select hash, raw from batch where version = 3 and state = 'open'").fetchall():
        sector, camera, chip, images, digest = I.read_strip(raw)[:5]
        keys = I.image_keys(archive, sector, camera, chip)
        if len(keys) != images or I.keys_hash(keys) != digest:
            con.execute("update batch set state = 'retired' where hash = ?", (h,))
            n += 1
            print("batch %s retired: sector %d camera %d CCD %d has %d images, the strip names %d" % (h[:12], sector, camera, chip, len(keys), images), flush=True)
    con.commit()
    return n


def next_strip(con, rng, archive=None):
    """cuts the next strip of the newest settled sector of full-frame images not done yet; False when there is none"""
    import strips as T
    archive = archive or I.Archive()
    state = lambda k: (con.execute("select value from state where key = ?", (k,)).fetchone() or [""])[0]  # noqa: E731
    # the survey sectors, newest first; the archive also holds folders with other numbers (s1751), left out
    sectors = sorted((int(d[-5:-1]) for d in archive.list(I.ROOT, True) if re.search(r"/s0\d{3}/$", d)), reverse=True)[SETTLED:]
    for sector in sectors:
        if state("images-done:%d" % sector):
            continue
        plan = T.strips_of(sector)
        at = int(state("images-cursor:%d" % sector) or 0)
        while at < len(plan):
            camera, chip, first = plan[at]
            name = "images-ccd:%d-%d-%d" % (sector, camera, chip)
            info = json.loads(state(name) or "null")
            if info is None:
                keys, header = T.ccd(archive, sector, camera, chip)
                info = {"count": len(keys), "hash": I.keys_hash(keys).hex() if keys else "", "header": header}
                con.execute("insert or replace into state values (?, ?)", (name, json.dumps(info)))
                con.commit()
                info["keys"] = keys
            at += 1
            con.execute("insert or replace into state values (?, ?)", ("images-cursor:%d" % sector, str(at)))
            con.commit()
            if not info["count"]:
                continue
            found = T.stars(info["header"], first)
            if found:
                keys = info.get("keys") or T.ccd(archive, sector, camera, chip)[0]
                if len(keys) != info["count"] or I.keys_hash(keys).hex() != info["hash"]:
                    con.execute("delete from state where key = ?", (name,))  # the archive changed: read the CCD again
                    con.commit()
                    return True
                cut_strip(con, sector, camera, chip, first, keys, found, rng)
                return True
        con.execute("insert or replace into state values (?, '1')", ("images-done:%d" % sector,))
        con.commit()
    return False


def fresh(con, keys):
    """the keys whose star and sector are in no batch yet"""
    out = []
    for k in keys:
        gaia, sector = re.search(r"gaiaid-(\d+)", k).group(1), int(re.search(r"/s(\d{4})/", k).group(1))
        if not con.execute("select 1 from curve where gaia = ? and sector = ?", (gaia, sector)).fetchone():
            out.append(k)
    return out


def take(con, keys, rows, a, rng, progress=None):
    """reads light curve files into `rows` and cuts a batch each time `a.size` rows are there; `progress(key)` is
    called after a cut: every file up to `key` is then in a batch"""
    import hunt_faint as H
    from prepare import slots
    for k in keys:
        began, sector = time.time(), int(re.search(r"/s(\d{4})/", k).group(1))
        gaia = re.search(r"gaiaid-(\d+)", k).group(1)
        if con.execute("select 1 from curve where gaia = ? and sector = ?", (gaia, sector)).fetchone():
            continue
        try:
            r, t, f = H.load(k)
            if t is not None:
                x, start, scale = slots(t, f)
                rows.append((r, x, start, 0, sector, scale))
                if rng.random() < 0.1:
                    rows.append((r, flip(x), start, 1, sector, scale))
        except Exception as e:  # one unreadable file must not stop a run of weeks
            if isinstance(e, (URLError, ConnectionError, TimeoutError)) and not isinstance(e, HTTPError):
                raise  # the archive is away: the file is read later, not left out
            print("skipped %s: %s" % (k.rsplit("/", 1)[-1], str(e)[:60]), flush=True)
        if len(rows) >= a.size:
            cut(con, rows, rng)
            if progress:
                progress(k)
        time.sleep(max(0.0, 1.0 / a.pace - (time.time() - began)))


def ingest(a):
    import hunt_faint as H
    con, rng, rows = db(a.db, True), np.random.default_rng(a.seed), []
    if a.strip:  # one batch of version 3: SECTOR CAMERA CCD FIRST_ROW, at most --limit stars
        import strips as T
        sector, camera, chip, first = a.strip
        keys, header = T.ccd(I.Archive(), sector, camera, chip)
        found = T.stars(header, first)[:a.limit]
        print("%d images, %d stars in the strip" % (len(keys), len(found)), flush=True)
        cut_strip(con, sector, camera, chip, first, keys, found, rng)
        return
    keys = H.fields(a.fields, a.per, rng)
    if a.list:  # batches of version 2: keys only
        for i in range(0, len(keys), a.size):
            new = fresh(con, keys[i:i + a.size])
            if new:
                cut_list(con, new, rng)
        return
    take(con, keys, rows, a, rng)
    if rows:
        cut(con, rows, rng)


def watch(a):
    import hunt_faint as H
    con, rng, rows = db(a.db, True), np.random.default_rng(), []
    state = lambda k: (con.execute("select value from state where key = ?", (k,)).fetchone() or [""])[0]  # noqa: E731

    def remember(k, v):
        con.execute("insert or replace into state values (?, ?)", (k, v))
        con.commit()

    # `position` is where the reading has got to, `cursor:` in the database where it can start again: the light
    # curves read since the last batch are in memory only, so the cursor moves when a batch is cut
    todo, position, next_look, last_feed, last_audit, strips_left, last_stale, idle = [], {}, 0.0, 0.0, time.time(), True, 0.0, False

    def write_feed():  # the file the page of the site reads, replaced in one step, at most once a minute
        nonlocal last_feed
        if a.feed and time.time() - last_feed >= 60:
            with open(a.feed + ".part", "w") as f:
                json.dump(feed(con), f, separators=(",", ":"))
            os.replace(a.feed + ".part", a.feed)
            last_feed = time.time()

    def step():
        nonlocal todo, next_look, last_audit, strips_left, last_stale, idle
        write_feed()
        settle(a, con)
        # the batches ahead are the open ones no miner has answered: a batch that waits for its second miner is no work
        # for the miner that sent the first result, and a miner alone would run out of batches
        open1, open2 = (con.execute("""select count(*) from batch b where b.state = 'open' and coalesce(b.version, 1) = ?
                                       and not exists (select 1 from result r where r.batch = b.hash)""", (v,)).fetchone()[0] for v in (1, 2))
        # preparing a strip takes minutes: miners get their batches of stars first, and a strip is prepared when they
        # have a line of batches ahead or when there was nothing to cut
        quiet, idle = idle or open2 >= a.ahead, True
        if time.time() - last_stale >= 3600:  # the archive can change under a strip that waits
            last_stale = time.time()
            try:
                retire_stale(con)
            except (OSError, ValueError) as e:
                print("strips not checked: %s" % str(e)[:80], flush=True)
        if quiet and a.ahead_images and strips_left and con.execute("select count(*) from batch where state = 'open' and version = 3").fetchone()[0] < a.ahead_images:
            try:
                strips_left = next_strip(con, rng)
            except (OSError, ValueError) as e:  # the archive or the catalog is away: try again on the next round
                print("strip skipped: %s" % str(e)[:80], flush=True)
        if a.audit_every and time.time() - last_audit >= a.audit_every * 3600:
            try:
                audit(con)
            except (OSError, ValueError) as e:
                print("audit skipped: %s" % str(e)[:80], flush=True)
            last_audit = time.time()
        if open1 >= a.ahead and open2 >= a.ahead:
            return 30
        if con.execute("select count(*) from batch where state = 'open' and coalesce(version, 1) < 3").fetchone()[0] - open1 - open2 >= a.waiting:
            return 30  # a miner alone: its answers wait for a second miner, and there are enough of them
        if time.time() >= next_look:  # the newest sector first
            sectors = sorted((d for d in H.listing(ARCHIVE, dirs=True) if re.search(r"/s\d{4}/$", d)), reverse=True)
            todo, next_look = [s for s in sectors if not state("done:" + s)], time.time() + a.every * 3600
        if not todo:
            return 30
        sector = todo[0]
        position.setdefault(sector, state("cursor:" + sector))
        keys = H.listing(sector, after=position[sector], n=a.size if open2 < a.ahead else a.page)
        if not keys:
            if rows:
                cut(con, rows, rng)
            remember("done:" + sector, "1")
            todo.pop(0)
            print("sector %s read to the end" % sector[-6:-1], flush=True)
            return 0
        idle = False
        if open2 < a.ahead:  # a batch of keys: the server reads no file here but the few it checks
            new = fresh(con, keys)
            if new:
                cut_list(con, new, rng)
            remember("cursor:" + sector, keys[-1])
        else:
            take(con, keys, rows, a, rng, lambda k, sector=sector: remember("cursor:" + sector, k))
        position[sector] = keys[-1]
        return 0

    def forget():  # the light curves in memory are read again, from the cursor in the database
        rows.clear()
        position.clear()

    keep_on(con, step, forget)


def check_list(con, batch, raw, body, job=A.DIPS):
    """why a result of version 2 is refused, or '' ; of version 5 with the job of pulse.py"""
    g = job.grid
    try:
        named, recs = A.read_result(body, job.version, A.MOST_ITEMS, g.max_slots)
    except (ValueError, S.struct.error):
        return "not a result file"
    if named.hex() != batch or len(recs) != len(A.read_list(raw, job.version)):
        return "not the result of this batch"
    for idx, known in con.execute("select idx, known from curve where batch = ? and known is not null", (batch,)):
        if recs[idx]["bytes"] != known:
            return "wrong entries"
    if any(r["status"] != A.SEARCHED and any(e[0] for e in r["entries"]) for r in recs):
        return "entries without a search"
    searched = [r for r in recs if r["status"] == A.SEARCHED]
    for _ in range(SPOT if searched else 0):
        r, k = random.choice(searched), random.randrange(S.KEEP)
        s, p, start, q = r["entries"][k]
        if s and (q >= len(g.widths) or not g.p_min <= p <= g.p_max or S.slow_score(r["slots"], p, start, q, g) != s):
            return "wrong score"
    return ""


def check_strip(con, batch, raw, body):
    """why a result of version 3 is refused, or '': the server reads no image here, so it checks the form, the entries
    of a light curve that was not searched, and a few scores on the slots; an audit reads a whole batch now and then"""
    try:
        named, recs = I.read_result(body)
    except (ValueError, S.struct.error):
        return "not a result file"
    if named.hex() != batch or len(recs) != len(I.read_strip(raw)[7]):
        return "not the result of this batch"
    if any(r["status"] not in (A.SEARCHED, A.TOO_FEW, A.UNUSABLE) or r["tic"] or r["ra"] or r["dec"] or r["tmag"] for r in recs):
        return "not a record of version 3"
    if any(r["status"] != A.SEARCHED and any(e[0] for e in r["entries"]) for r in recs):
        return "entries without a search"
    searched = [r for r in recs if r["status"] == A.SEARCHED]
    for _ in range(SPOT if searched else 0):
        r, k = random.choice(searched), random.randrange(S.KEEP)
        s, p, start, q = r["entries"][k]
        if s and (q >= len(S.WIDTHS) or not S.P_MIN <= p <= S.P_MAX or S.slow_score(r["slots"], p, start, q) != s):
            return "wrong score"
    return ""


def check_moving(con, batch, raw, body):
    """why a result of version 4 is refused, or '': the pairs of speeds the server computed must match, and for a
    few others the pixel the result names must have the score it gives"""
    stack = M.read_batch(raw)
    V = stack[2].shape[1]
    try:
        named, rows = M.read_result(body)
    except (ValueError, S.struct.error):
        return "not a result file"
    if named.hex() != batch or len(rows) != V * V:
        return "not the result of this batch"
    for idx, known in con.execute("select idx, known from curve where batch = ? and known is not null", (batch,)):
        if rows[idx].tobytes() != known:
            return "wrong entries"
    if (rows[:, 0] < 0).any() or (rows[:, 2] > rows[:, 3]).any() or (rows[:, 3] > rows[:, 4]).any():
        return "wrong entries"
    for _ in range(SPOT):
        p = random.randrange(V * V)
        best, pixel = int(rows[p, 0]), int(rows[p, 1])
        if not 0 <= pixel < stack[0][0].size or M.path_score(*stack, *divmod(p, V), pixel) != best:
            return "wrong score"
    return ""


def check(con, batch, raw, body):
    """why a result file is refused, or '' """
    if raw[4:6] == bytes([M.VERSION, 0]):
        return check_moving(con, batch, raw, body)
    if raw[4:6] == bytes([A.LIST_VERSION, 0]):
        return check_list(con, batch, raw, body)
    if raw[4:6] == bytes([5, 0]):
        import pulse  # it reads science/tess-faint, which the process that serves does not need before
        return check_list(con, batch, raw, body, pulse.JOB)
    if raw[4:6] == bytes([I.VERSION, 0]):
        return check_strip(con, batch, raw, body)
    count = S.struct.unpack_from("<I", raw, 8)[0]
    try:
        named, rows = S.read_result(body)
    except (ValueError, S.struct.error):
        return "not a result file"
    if named.hex() != batch or len(rows) != count:
        return "not the result of this batch"
    for idx, known in con.execute("select idx, known from curve where batch = ? and known is not null", (batch,)):
        if entries(body, idx) != known:
            return "wrong entries"
    curves = S.read_batch(raw)
    for _ in range(SPOT):
        i, k = random.randrange(count), random.randrange(S.KEEP)
        s, p, start, q = rows[i][k]
        if s and (q >= len(S.WIDTHS) or not S.P_MIN <= p <= S.P_MAX or S.slow_score(curves[i], p, start, q) != s):
            return "wrong score"
    return ""


def agree(con, batch):
    """sets the state of a batch from its results: agreed when two miners sent the same file"""
    hashes = [h for h, in con.execute("select hash from result where batch = ?", (batch,))]
    same = [h for h in set(hashes) if hashes.count(h) >= 2]
    if same:
        con.execute("update batch set state = 'agreed', answer = ? where hash = ?", (same[0], batch))
        version = con.execute("select version from batch where hash = ?", (batch,)).fetchone()[0]
        if version in (2, 3):
            flatten(con, batch, con.execute("select raw from result where batch = ? and hash = ? limit 1", (batch, same[0])).fetchone()[0], version)
    elif len(set(hashes)) >= 2:
        con.execute("update batch set state = 'disputed' where hash = ?", (batch,))


def settle(a, con=None):
    """computes the result of each disputed batch and drops the results that differ from it"""
    con = con or db(a.db, True)
    for batch, raw, version in con.execute("select hash, raw, version from batch where state = 'disputed'").fetchall():
        if version in (3, 4):  # two miners differ on a strip or a stack: it goes back in play rather than be computed here
            reopen(con, batch)
            con.commit()
            print("batch %s reopened after a dispute" % batch[:12], flush=True)
            continue
        right = compute(raw, version)
        name = hashlib.sha256(right).hexdigest()
        wrong = [m for m, h in con.execute("select miner, hash from result where batch = ?", (batch,)) if h != name]
        con.execute("update batch set state = 'agreed', answer = ? where hash = ?", (name, batch))
        con.executemany("insert into refused values (?, ?, 'lost a dispute', ?)", [(m, batch, time.time()) for m in wrong])
        con.execute("delete from result where batch = ? and hash != ?", (batch, name))
        con.execute("insert or ignore into result values (?, 'server', ?, ?, ?, 'batch_server', '', '')", (batch, name, right, time.time()))
        if version in (2, 3):
            flatten(con, batch, right, version)
        con.commit()
        print("batch %s settled, %d wrong result(s)" % (batch[:12], len(wrong)), flush=True)


def compute(raw, version):
    """the right result of a batch: versions 2 and 5 read every file of the batch, version 3 every strip of its images,
    version 4 every pair of speeds of its stack"""
    if version == 5:
        import pulse
        return pulse.run_list(raw)
    return A.run_list(raw) if version == 2 else I.run_strip(raw) if version == 3 else M.run(raw) if version == 4 else S.run(raw)


AUDIT_STARS = 8  # stars of a strip the audit measures again: the whole strip would take hours and gigabytes of memory here


def reopen(con, batch, why=None):
    """a batch of version 3 or 4 back in play: its results and signals dropped, and the miners that sent them refused
    once when `why` says why. The server never measures a whole strip or searches a whole stack itself."""
    if why:
        con.executemany("insert into refused values (?, ?, ?, ?)",
                        [(m, batch, why, time.time()) for m, in con.execute("select miner from result where batch = ? and miner != 'server'", (batch,))])
    con.execute("delete from result where batch = ?", (batch,))
    con.execute("delete from signal where batch = ?", (batch,))
    con.execute("update batch set state = 'open', answer = null, sifted = (version = 4), audited = 0, flat = null, flat_result = null where hash = ?", (batch,))
    con.execute("update curve set status = -1 where batch = ?", (batch,))


def audit(con, rng=random):
    """reads the strip of one agreed batch of version 3 again from the archive, the oldest not audited, and measures
    AUDIT_STARS of its stars: when one record differs from the miners' answer, the batch is reopened and the miners that
    sent that answer are refused once"""
    row = con.execute("select hash, raw, answer from batch where version = 3 and state = 'agreed' and audited = 0 order by made limit 1").fetchone()
    if not row:
        return False
    batch, raw, answer = row
    body = con.execute("select raw from result where batch = ? and hash = ? limit 1", (batch, answer)).fetchone()[0]
    recs = I.read_result(body)[1]
    picked = sorted(rng.sample(range(len(recs)), min(AUDIT_STARS, len(recs))))
    right = I.run_strip(raw, only=picked)
    con.execute("update batch set audited = 1 where hash = ?", (batch,))
    if right != [recs[i]["bytes"] for i in picked]:
        reopen(con, batch, "failed an audit")
        print("batch %s failed its audit" % batch[:12], flush=True)
    con.commit()
    return True


def counts(con):
    one = lambda q: con.execute(q).fetchone()[0]  # noqa: E731
    return {"batches": one("select count(*) from batch"), "agreed": one("select count(*) from batch where state = 'agreed'"),
            "disputed": one("select count(*) from batch where state = 'disputed'"),
            "to_sort": one("select count(*) from batch where state = 'agreed' and sifted = 0"),
            "light_curves": one("select count(*) from curve c where c.flipped = 0 and " + SEARCHED),
            "searched": one("select count(*) from curve c join batch b on b.hash = c.batch where b.state = 'agreed' and c.flipped = 0 and " + SEARCHED),
            "open": {"v%d" % v: one("select count(*) from batch where state = 'open' and coalesce(version, 1) = %d" % v) for v in range(1, 6)},
            "results": one("select count(*) from result"), "miners": one("select count(distinct miner) from result where miner != 'server'"),
            "refused": one("select count(*) from refused")}


def moving(con, least=7.0, most=200):
    """the search for moving objects as the page of the site shows it: how far the reading of the archive has got,
    the stacks, and the strongest path of each agreed stack when it stands `least` sigmas or more above the other
    paths of its stack. Such a path is a candidate and nothing more: it has not been seen a second time."""
    one = lambda q: con.execute(q).fetchone()[0]  # noqa: E731
    state = lambda k: json.loads((con.execute("select value from state where key = ?", (k,)).fetchone() or ["null"])[0])  # noqa: E731
    stacks = [json.loads(v) for (v,) in con.execute("select value from state where key like 'moving:%'")]
    best = sorted(([*a["found"][0], a["name"]] for a in stacks if a.get("found") and a["found"][0][0] >= least), key=lambda c: -c[0])
    now = state("moving-band") or state("moving-field")
    return {"stacks": one("select count(*) from batch where version = 4"),
            "agreed": one("select count(*) from batch where version = 4 and state = 'agreed'"),
            "waiting": one("select count(*) from batch where version = 4 and state = 'open'"),
            "fields_left": len(state("moving-plan") or []) + bool(state("moving-field")),
            "field": "sector %d, camera %d, CCD %d" % (now["sector"], now["camera"], now["ccd"]) if now else "",
            "least": least, "candidates": best[:most]}


def feed(con):
    """the file the page of the site reads"""
    import sift
    return sift.feed(con) | {"server": counts(con), "moving": moving(con)}


class Handler(BaseHTTPRequestHandler):
    path_db, behind_proxy = "", False
    server_version, timeout = "neb-sky/1", 20
    seen, lock = {}, threading.Lock()
    feed, feeding = (0.0, b""), threading.Lock()
    stack = threading.Semaphore(1)

    def reply(self, code, body=b"", kind="application/octet-stream"):
        self.send_response(code)
        self.send_header("content-type", kind)
        self.send_header("content-length", str(len(body)))
        self.send_header("access-control-allow-origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def who(self):
        """(text fields, miner, network address): the miner is its NEB address when it gives one"""
        q = parse_qs(urlparse(self.path).query)
        f = {k: "".join(c for c in q.get(k, [""])[0][:TEXT] if c.isprintable()) for k in ("software", "device", "address")}
        net = self.client_address[0]
        if self.behind_proxy:  # the last hop is the one the proxy saw
            net = (self.headers.get("x-forwarded-for") or net).split(",")[-1].strip()[:TEXT]
        return f, f["address"] or net, net

    def allowed(self, con, miner, net):
        """False after the reply when this address asks too often or this miner was refused too many times"""
        now = time.time()
        with self.lock:
            if len(self.seen) > 100000:
                self.seen.clear()
            tokens, last = self.seen.get(net, (float(PER_MINUTE), now))
            tokens = min(float(PER_MINUTE), tokens + (now - last) * PER_MINUTE / 60.0)
            self.seen[net] = (max(tokens - 1.0, 0.0), now)
        if tokens < 1.0:
            self.reply(429, b"too many requests", "text/plain")
            return False
        if con.execute("select count(*) from refused where miner in (?, ?) and at > ?", (miner, net, now - 86400)).fetchone()[0] >= MOST_REFUSALS:
            self.reply(403, b"too many refused results", "text/plain")
            return False
        return True

    def do_GET(self):
        with closing(db(self.path_db)) as con:
            route = urlparse(self.path).path
            if route == "/sky/v1/status":
                return self.reply(200, json.dumps(counts(con)).encode(), "application/json")
            if route == "/sky/v1/signals":
                # one request rebuilds the feed; the others get the last copy, or wait if there is none yet
                if time.time() - Handler.feed[0] > 30 and Handler.feeding.acquire(blocking=not Handler.feed[1]):
                    try:
                        if time.time() - Handler.feed[0] > 30:
                            Handler.feed = (time.time(), json.dumps(feed(con), separators=(",", ":")).encode())
                    finally:
                        Handler.feeding.release()
                return self.reply(200, Handler.feed[1], "application/json")
            if route not in ("/sky/v1/batch", "/sky/v2/batch", "/sky/v3/batch", "/sky/v4/batch", "/sky/v5/batch"):
                return self.reply(404)
            version = int(route[6])
            _, miner, net = self.who()
            if not self.allowed(con, miner, net):
                return None
            # a stack is tens of megabytes: one leaves at a time, and a miner that comes meanwhile is told there is none
            if version == 4 and not Handler.stack.acquire(blocking=False):
                return self.reply(204)
            try:
                # a batch this miner has not answered: one that waits for its second miner first, so two miners
                # agree on a batch before they start others
                row = con.execute("""select b.raw from batch b where b.state = 'open' and coalesce(b.version, 1) = ?
                                     and not exists (select 1 from result r where r.batch = b.hash and r.miner = ?)
                                     order by (select count(*) from result r where r.batch = b.hash) desc, random() limit 1""", (version, miner)).fetchone()
                return self.reply(200, row[0]) if row else self.reply(204)
            finally:
                if version == 4:
                    Handler.stack.release()

    def do_POST(self):
        if urlparse(self.path).path not in ("/sky/v1/result", "/sky/v2/result", "/sky/v3/result", "/sky/v4/result", "/sky/v5/result"):
            return self.reply(404)
        size = int(self.headers.get("content-length") or 0) if (self.headers.get("content-length") or "0").isdigit() else 0
        if not 44 <= size <= MOST_BYTES:
            return self.reply(413)
        with closing(db(self.path_db)) as con:
            f, miner, net = self.who()
            if not self.allowed(con, miner, net):
                return None
            body = self.rfile.read(size)
            batch = body[8:40].hex()
            row = con.execute("select raw, state from batch where hash = ?", (batch,)).fetchone()
            if not row:
                return self.reply(404, b"unknown batch", "text/plain")
            if row[1] != "open" or con.execute("select count(*) from result where batch = ?", (batch,)).fetchone()[0] >= MOST_RESULTS:
                return self.reply(409, b"this batch is settled", "text/plain")
            why = check(con, batch, row[0], body)
            if why:
                con.execute("insert into refused values (?, ?, ?, ?)", (miner, batch, why, time.time()))
                con.commit()
                return self.reply(422, why.encode(), "text/plain")
            con.execute("insert or ignore into result values (?, ?, ?, ?, ?, ?, ?, ?)",
                        (batch, miner, hashlib.sha256(body).hexdigest(), body, time.time(), f["software"], f["device"], f["address"]))
            agree(con, batch)
            con.commit()
            return self.reply(200, b"ok", "text/plain")

    def do_OPTIONS(self):
        self.reply(204)

    def log_message(self, *args):
        pass


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=("serve", "watch", "sort", "ingest", "settle", "sift", "status"))
    p.add_argument("db")
    p.add_argument("--fields", type=int, default=4, help="ingest: random places of the sector")
    p.add_argument("--per", type=int, default=50, help="ingest: light curve files after each place")
    p.add_argument("--list", action="store_true", help="ingest: batches of version 2, which name the files for the miners to read")
    p.add_argument("--strip", type=int, nargs=4, metavar=("SECTOR", "CAMERA", "CCD", "FIRST"), help="ingest: one batch of version 3")
    p.add_argument("--limit", type=int, default=I.MOST_STARS, help="ingest --strip: most stars")
    p.add_argument("--size", type=int, default=64, help="light curves in a batch")
    p.add_argument("--pace", type=float, default=2.0, help="most files read from the archive per second")
    p.add_argument("--pixel-every", type=float, default=60.0, help="seconds between two pixel tests (about 10 MB each)")
    p.add_argument("--page", type=int, default=25, help="watch: light curve files read between two rounds of settling and feed writing")
    p.add_argument("--ahead", type=int, default=50, help="watch: batches that may wait for miners")
    p.add_argument("--waiting", type=int, default=100000, help="watch: batches of stars that may wait for their second miner")
    p.add_argument("--every", type=float, default=6.0, help="watch: hours between two looks for new sectors")
    p.add_argument("--ahead-images", type=int, default=0, help="watch: strips of full-frame images (version 3) that may wait for miners; 0 cuts none")
    p.add_argument("--audit-every", type=float, default=24.0, help="watch: hours between two audits of a batch of version 3 (it reads the whole strip); 0 for none")
    p.add_argument("--feed", help="watch: file to rewrite with what the page of the site shows")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8787)
    p.add_argument("--cert", help="serve: certificate chain, PEM; with --key the server speaks HTTPS")
    p.add_argument("--key")
    p.add_argument("--behind-proxy", action="store_true", help="serve: take the network address from x-forwarded-for")
    a = p.parse_args()
    if a.command == "ingest":
        ingest(a)
    elif a.command == "watch":
        watch(a)
    elif a.command == "sort":
        import sift
        sift.watch(db(a.db, True), a.pixel_every)
    elif a.command == "settle":
        settle(a)
    elif a.command == "sift":
        import sift
        sift.run(db(a.db, True), a.pixel_every)
    elif a.command == "status":
        print(json.dumps(counts(db(a.db, True))))
    else:
        db(a.db, True).close()
        Handler.path_db, Handler.behind_proxy = a.db, a.behind_proxy
        httpd = ThreadingHTTPServer((a.host, a.port), Handler)
        if a.cert:
            ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ctx.load_cert_chain(a.cert, a.key)
            httpd.socket = ctx.wrap_socket(httpd.socket, server_side=True)
        print("serving on %s://%s:%d" % ("https" if a.cert else "http", a.host, a.port), flush=True)
        httpd.serve_forever()


if __name__ == "__main__":
    main()
