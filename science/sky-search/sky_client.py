"""A miner of the sky search, as small as it gets: asks the batch server for a batch, runs the search, posts the
result (spec/sky-search.md). It asks for a batch of version 5, then of version 2 (it then reads the files from the
archive), and for a batch of version 1 when the server has none.

    python sky_client.py [--url http://127.0.0.1:8787] [--address NEB_ADDRESS] [--engine COMMAND] [--light] [--once]

Without `--engine` the Python reference runs the search. With it, for a batch of version 1, COMMAND is run with two more arguments, the
batch file and the result file to write: any implementation of the job can be tried against a server this way.
"""
import argparse
import os
import shlex
import subprocess
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request

import archive as A
import images as I
import pulse as P
import sky_ref as S


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:8787")
    p.add_argument("--address", default="")
    p.add_argument("--software", default="sky_client 1")
    p.add_argument("--device", default="")
    p.add_argument("--engine", default="")
    p.add_argument("--once", action="store_true", help="stop when the server has no batch left")
    p.add_argument("--light", action="store_true", help="leave out batches of version 3: strips of full-frame images, hundreds of MB each")
    a = p.parse_args()
    query = urllib.parse.urlencode({"software": a.software, "device": a.device, "address": a.address})
    while True:
        version, raw = 2, b""
        for v in ((5, 2) if a.light else (3, 5, 2)):  # version 3 unless --light, then 5 and 2: this miner reads the archive itself
            try:
                with urllib.request.urlopen("%s/sky/v%d/batch?%s" % (a.url, v, query), timeout=60) as r:
                    version, raw = v, (r.read() if r.status == 200 else b"")
            except urllib.error.HTTPError as e:
                if e.code != 404:
                    raise
            if raw:
                break
        if not raw:
            version = 1
            with urllib.request.urlopen("%s/sky/v1/batch?%s" % (a.url, query), timeout=60) as r:
                raw = r.read() if r.status == 200 else b""
        if not raw:
            if a.once:
                return
            time.sleep(30)
            continue
        began = time.time()
        if a.engine and version == 1:
            with tempfile.TemporaryDirectory() as d:
                batch, out = os.path.join(d, "batch"), os.path.join(d, "result")
                open(batch, "wb").write(raw)
                subprocess.run(shlex.split(a.engine) + [batch, out], check=True)
                result = open(out, "rb").read()
        else:
            result = I.run_strip(raw) if version == 3 else P.run_list(raw) if version == 5 else A.run_list(raw) if version == 2 else S.run(raw)
        try:
            with urllib.request.urlopen(urllib.request.Request("%s/sky/v%d/result?%s" % (a.url, version, query), result), timeout=60) as r:
                answer = r.read().decode()
        except urllib.error.HTTPError as e:
            answer = "refused: " + e.read().decode()
        count = len(I.read_strip(raw)[7]) if version == 3 else len(A.read_list(raw, version)) if version in (2, 5) else len(S.read_batch(raw))
        print("batch %s (version %d): %d light curves in %.1f s, %s" % (S.blake3(raw).hex()[:12], version, count, time.time() - began, answer), flush=True)


if __name__ == "__main__":
    main()
