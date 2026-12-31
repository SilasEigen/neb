"""The loop of the services that run for weeks: an archive away or a busy database is waited for, not a reason to stop."""
import sqlite3
import time
from http.client import HTTPException


def busy(e):
    """another process held the database for longer than `db` waits: the same work passes a little later"""
    return isinstance(e, sqlite3.OperationalError) and ("locked" in str(e) or "busy" in str(e))


def keep_on(con, step, forget=lambda: None, pause=60):
    """calls `step` for ever, each time after the seconds the last call returned. A service away or a busy database
    puts the work off by `pause` seconds: what was not committed is undone, and `forget` drops what `step` had in memory"""
    while True:
        try:
            wait = step()
        except (OSError, HTTPException, sqlite3.OperationalError) as e:
            if isinstance(e, sqlite3.OperationalError) and not busy(e):
                raise
            con.rollback()
            forget()
            print("put off: %s" % str(e)[:80], flush=True)
            wait = pause
        time.sleep(wait)
