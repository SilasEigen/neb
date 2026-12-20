"""Send a TESS star to the planet check contract on GenLayer Studionet, and read what came back.

    python hunt.py wallet                                  create the key file if missing, fund it, print the address
    python hunt.py first TIC PERIOD                        entry already credited for this dip, or -1
    python hunt.py submit TIC GAIA SECTOR CAM CCD PERIOD   send a star, wait for the verdict, print it
    python hunt.py show [INDEX]                            one verdict (default: the last)
    python hunt.py score [ADDRESS]                         points of an address (default: yours)
    python hunt.py board                                   every address with points
    python hunt.py appeal TX                               ask a larger jury to vote again on a decided transaction

Needs genlayer-py. The key file is HUNT_KEY (default ~/.planet-hunt.key): Studionet test GEN only, keep it out of
any repository. Stars go to the checker the NEB hunt feed names, once the registry confirms it may write there;
PLANET_CHECK forces an address. PLANET_REGISTRY overrides the address of the registry (verdicts and points are read
from it).
"""
import json
import os
import sys
import time
import urllib.request

from genlayer_py import create_account, create_client
from genlayer_py.chains import studionet

CONTRACT = "0x6Ce493f4240FbFBE071367ef795AE3d5A24dc497"  # the checker this script knows; see checker()
REGISTRY = os.environ.get("PLANET_REGISTRY", "0x8f76860dab154d7049c5047a8109425c3BeDeE6B")  # the registry
FEED = "https://neuralenginebyte.org/science/hunt.json"  # names the checker in service
KEY = os.environ.get("HUNT_KEY", os.path.join(os.path.expanduser("~"), ".planet-hunt.key"))


def checker(c):
    """PLANET_CHECK if set, else the checker the feed names, if the registry lets it write; else CONTRACT"""
    if os.environ.get("PLANET_CHECK"):
        return os.environ["PLANET_CHECK"]
    try:
        req = urllib.request.Request(FEED, headers={"User-Agent": "planet-hunt"})
        named = json.loads(urllib.request.urlopen(req, timeout=30).read())["contract"]
        if read(c, "checker_name", named):  # only the registry owner can allow a checker
            return named
    except Exception:
        pass
    return CONTRACT


def client():
    if not os.path.exists(KEY):
        fd = os.open(KEY, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        os.write(fd, create_account().key.hex().encode())
        os.close(fd)
    acct = create_account(bytes.fromhex(open(KEY).read().strip().removeprefix("0x")))
    return acct, create_client(chain=studionet, account=acct)


def read(c, name, *args):
    return c.read_contract(address=REGISTRY, function_name=name, args=list(args))


def main(argv):
    if not argv:
        sys.exit(__doc__)
    cmd, a = argv[0], argv[1:]
    acct, c = client()
    if cmd == "wallet":
        if c.w3.eth.get_balance(acct.address) < 10 ** 17:
            c.fund_account(acct.address, 10 ** 18)  # Studionet faucet: test GEN, no key, no purchase
        print(acct.address, c.w3.eth.get_balance(acct.address) / 1e18, "test GEN")
    elif cmd == "first":
        print(read(c, "first_of", int(a[0]), a[1]))
    elif cmd == "submit":
        tic, gaia, sector, cam, ccd, period = int(a[0]), a[1], int(a[2]), int(a[3]), int(a[4]), a[5]
        # the validators download the curve and read the catalogs at four archives: give them time
        start = read(c, "count")  # the verdict of this send will be at this place or after it
        e = c.estimate_transaction_fees({"leaderTimeunitsAllocation": 600, "validatorTimeunitsAllocation": 600})
        tx = c.write_contract(address=checker(c), function_name="submit", args=[tic, gaia, sector, cam, ccd, period],
                              fees={"distribution": e["distribution"], "feeValue": e["feeValue"]})
        print("tx", tx.hex() if hasattr(tx, "hex") else tx, flush=True)
        r = c.wait_for_transaction_receipt(tx, wait_until="decided", interval=5000, retries=120)
        print(r.get("status_name"), r.get("result_name"))
        if r.get("result_name") not in ("MAJORITY_AGREE", "AGREE"):
            sys.exit("nothing stored: the validators did not agree or a source did not answer. Try again later.")
        n = read(c, "count")
        for _ in range(40):  # the checker hands the verdict to the registry in a second transaction: wait for it
            for i in range(n - 1, start - 1, -1):
                e = json.loads(read(c, "get", i))
                if e.get("by", "").lower() == acct.address.lower() and e.get("tic") == tic and e.get("period") == period:
                    return print(json.dumps(e, indent=1))
            time.sleep(15)
            n = read(c, "count")
        print("accepted, and the verdict is not in the registry yet (%d entries). Read it later: python hunt.py show" % n)
    elif cmd == "show":
        n = read(c, "count")
        if not n:
            sys.exit("no verdict stored yet")
        print(json.dumps(json.loads(read(c, "get", int(a[0]) if a else n - 1)), indent=1))
    elif cmd == "score":
        print(read(c, "score", a[0] if a else acct.address))
    elif cmd == "board":
        n = read(c, "players_count")
        rows = [r for off in range(0, n, 100) for r in json.loads(read(c, "board", off, 100))]
        for who, pts in sorted(rows, key=lambda r: -r[1]):
            print(pts, who)
    elif cmd == "appeal":
        if not c.can_appeal(a[0]):
            sys.exit("this transaction cannot be appealed (window closed, or not decided yet)")
        print("charge", c.get_appeal_charge(a[0]) / 1e18, "test GEN")
        print("appeal sent", c.appeal_transaction(a[0]))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
