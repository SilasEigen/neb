"""The services of the batch server against failures, without network: python check_services.py

An archive away and a busy database put the work off and nothing is lost or cut twice, a miner alone gets batches up
to the limit, sorting goes on in its own process, and a catalog that takes its time does not keep the database busy.
"""
import os
import sqlite3
import sys
import tempfile
import types
from urllib.error import URLError

import numpy as np

import batch_server as B
import hunt_faint as H
import keep_on as K
import sift


class Stop(Exception):
    pass


def run(call, sleeps):
    """`call` until it has rested `sleeps` times; returns how long each rest was, those of 0 seconds left out"""
    rests, real = [], K.time

    def sleep(s):
        if s:
            rests.append(s)
            if len(rests) >= sleeps:
                raise Stop

    K.time = types.SimpleNamespace(sleep=sleep)
    try:
        call()
    except Stop:
        pass
    finally:
        K.time = real
    return rests


def key(n):
    return "%ss0051/cam1-ccd1/0000/0000/0000/%04d/hlsp_tglc_tess_ffi_gaiaid-%d-s0051-cam1-ccd1_tess_v1_llc.fits" % (B.ARCHIVE, n, n)


def check():
    path = os.path.join(tempfile.mkdtemp(), "sky.db")
    con, other = B.db(path, True), sqlite3.connect(path, timeout=0)
    one = lambda q: con.execute(q).fetchone()[0]  # noqa: E731
    keys, failures = [key(n) for n in range(1, 41)], [URLError("away"), ConnectionResetError("reset"), None, URLError("away")]

    def listing(prefix, after="", n=1000, dirs=False):
        if failures:
            e = failures.pop(0)
            if e:
                raise e
        return [B.ARCHIVE + "s0051/"] if dirs else [k for k in keys if k > after][:n]

    def away(k):
        raise URLError("away")

    H.listing, B.A.fetch = listing, away
    a = types.SimpleNamespace(db=path, ahead=3, waiting=5, size=4, page=4, every=6.0, ahead_images=0, audit_every=0, feed=None, pace=1000.0)
    H.load = away
    v2 = "select count(*) from batch where version = 2"
    for n in range(a.ahead):  # the line of version 1 is full: nothing reads a light curve file here
        con.execute("insert into batch (hash, raw, made) values (?, x'', 1)", ("old%d" % n,))
    con.commit()
    # three failures of the archive, then the line of batches fills up
    assert run(lambda: B.watch(a), 4)[:3] == [60, 60, 60] and not failures
    assert one(v2) == 3
    # a miner alone answers everything: it gets new batches until `waiting` of its answers wait
    for _ in range(4):
        for h, in con.execute("select hash from batch b where state = 'open' and version = 2 and not exists (select 1 from result r where r.batch = b.hash)").fetchall():
            con.execute("insert into result values (?, 'a', 'x', x'', 1, '', '', '')", (h,))
        con.commit()
        run(lambda: B.watch(a), 1)
    cut = one(v2)
    assert a.waiting <= cut < a.waiting + a.ahead + 1, cut
    # a second miner confirms: the reading goes on, through a busy database, and no light curve is cut twice or left out
    con.execute("update batch set state = 'agreed', sifted = 1 where version = 2")
    con.commit()
    real_db = B.db
    B.db = lambda p, create=False: quick(real_db(p, create))
    other.execute("begin immediate")
    assert run(lambda: B.watch(a), 1) == [60] and one(v2) == cut  # another process holds the database
    other.rollback()
    a.ahead = 100
    run(lambda: B.watch(a), 1)
    # a light curve file asked while the archive is away is put off, not left out
    try:
        B.take(con, [key(99)], [], a, np.random.default_rng(1))
        raise AssertionError("a file was left out")
    except URLError:
        pass
    B.db = real_db
    got = [int(g) for g, in con.execute("select gaia from curve where flipped = 0 order by cast(gaia as integer)")]
    assert got == list(range(1, 41)), got
    # an error that is not a busy database stops the service: it must be seen
    try:
        run(lambda: K.keep_on(con, lambda: con.execute("select * from nothing")), 1)
        raise AssertionError("an error was put off for ever")
    except sqlite3.OperationalError:
        pass
    # sorting: every agreed batch, one after the other, without a rest between two
    rng = np.random.default_rng(5)
    for b in range(3):
        rows = [({"gaia": str(1000 * b + 500 + i), "tic": "1", "ra": 1.0, "dec": 5.0, "tmag": 14.0}, rng.integers(-40, 41, 300).astype(np.int8), 0.0, 0, 40, 0.001) for i in range(2)]
        B.cut(con, rows, rng)
    for h, raw in con.execute("select hash, raw from batch where version = 1 and length(raw) > 0").fetchall():
        for m in "ab":
            body = B.S.run(raw)
            con.execute("insert into result values (?, ?, ?, ?, 1, '', '', '')", (h, m, B.hashlib.sha256(body).hexdigest(), body))
        B.agree(con, h)
    con.commit()
    assert B.counts(con)["to_sort"] == 3
    sift.recheck, recheck = lambda con, n: 0, sift.recheck
    assert run(lambda: sift.watch(con, 1e12), 1) == [30] and B.counts(con)["to_sort"] == 0
    sift.recheck = recheck
    # while a catalog answers, another process can write: two signals, so the first one is written when the second is asked
    for idx in (0, 1):
        con.execute("""update signal set verdict = 'on target', detail = '{"source": "1"}' where rowid = (select rowid from signal limit 1 offset ?)""", (idx,))
    con.commit()
    asked = []

    def listed(ra, dec, tic, period):
        other.execute("begin immediate")  # raises when the database is held
        other.rollback()
        asked.append(1)
        return []

    sift.listed = listed
    assert sift.recheck(con, 20) == 2 and len(asked) == 2
    print("ok: an archive away, a busy database, a miner alone, the sorting on its own")


def quick(con):
    """a connection that gives up at once on a busy database: the test does not wait 30 seconds"""
    con.execute("pragma busy_timeout = 50")
    return con


if __name__ == "__main__":
    sys.exit(check())
