# v0.1.0
# { "Depends": "py-genlayer:kzybg95x1gn21dw72m7hyg0maaap04n4nx55j9yt6fkdqxtz6bz0" }
"""Planet registry: the list of verdicts and the points, kept apart from the code that produces them.

A checker contract measures a star and sends its verdict here with record(). The checker can be replaced by a newer
one (set_checker); the verdicts already written stay, each with the address and the name of the checker that gave it.
Verdicts given before this registry existed are copied in once with import_entries(), in their original order, each
with the place it comes from (and its transaction, when known); seal() then closes the import for good.

The address that first sends a signal earns the points the checker gives it. The same star at the same period, half of
it or twice it, earns nothing a second time. Points only count submissions: they cannot be sent and are worth nothing.
"""
import json

import genlayer as gl
from genlayer.storage import DynArray, TreeMap


def same_signal(p, q):
    """True when periods p and q are the same dip: equal, or one twice the other, within 1%"""
    return any(abs(p / q - r) < 0.01 * r for r in (0.5, 1.0, 2.0))


def earlier(seen, p):
    """index of the entry already credited for this dip, or -1; seen is "index:period,index:period" of one star"""
    for item in seen.split(","):
        if item:
            i, q = item.split(":")
            if same_signal(p, float(q)):
                return int(i)
    return -1


class PlanetRegistry(gl.contract.Contract):
    entries: DynArray[str]
    points: TreeMap[str, gl.u256]  # lowercase address -> points
    seen: TreeMap[str, str]  # TIC -> "index:period,..." of the entries that earned points
    players: DynArray[str]  # addresses with points, in order of first credit
    checkers: TreeMap[str, str]  # lowercase address of a checker contract -> its name; "" once removed
    owner: str
    sealed: bool

    def __init__(self):
        self.owner = gl.message.sender_address.as_hex.lower()
        self.sealed = False

    def _owner(self):
        if gl.message.sender_address.as_hex.lower() != self.owner:
            raise gl.vm.UserError("only the owner")

    def _add(self, e, earned):
        """appends entry e; credits `earned` points to e["by"] unless this dip was credited before"""
        index, key, p = len(self.entries), str(e["tic"]), float(e["period"])
        seen = self.seen.get(key, "")
        first = earlier(seen, p)
        if first >= 0:
            earned = 0
        if earned:
            self.seen[key] = (seen + "," if seen else "") + "%d:%s" % (index, e["period"])
            who = str(e["by"]).lower()
            if who not in self.points:
                self.players.append(who)
            self.points[who] = self.points.get(who, 0) + earned
        e["points"], e["first"] = earned, first if first >= 0 else None
        self.entries.append(json.dumps(e, sort_keys=True))

    @gl.public.write
    def set_checker(self, address: str, name: str) -> None:
        """allows a checker contract to write here under this name; an empty name removes it"""
        self._owner()
        self.checkers[address.lower()] = name

    @gl.public.write
    def record(self, verdict: str, points: int) -> None:
        """a verdict from a checker: JSON with tic, period, by and whatever the checker measured"""
        who = gl.message.sender_address.as_hex.lower()
        name = self.checkers.get(who, "")
        if not name:
            raise gl.vm.UserError("not a checker of this registry")
        e = json.loads(verdict)
        if not (isinstance(e, dict) and isinstance(e.get("tic"), int) and float(e["period"]) > 0 and e.get("by")
                and 0 <= points <= 100):
            raise gl.vm.UserError("bad verdict")
        e["checker"], e["checker_name"] = who, name
        self._add(e, points)

    @gl.public.write
    def import_entries(self, batch: str, at: int, name: str) -> None:
        """entries of an earlier contract, copied as they were with their points. batch is a JSON list of
        {"entry": {...}, "source": "0x...:index"}; at is the number of entries this registry must hold before the
        batch, so a batch sent twice or out of order changes nothing"""
        self._owner()
        if self.sealed:
            raise gl.vm.UserError("the import is closed")
        if at != len(self.entries):
            raise gl.vm.UserError("this registry holds %d entries, not %d" % (len(self.entries), at))
        for item in json.loads(batch):
            e = item["entry"]
            e["checker"], e["checker_name"] = str(item["source"]), name
            self._add(e, int(e.get("points") or 0))

    @gl.public.write
    def seal(self) -> None:
        self._owner()
        self.sealed = True

    @gl.public.view
    def count(self) -> int:
        return len(self.entries)

    @gl.public.view
    def get(self, index: int) -> str:
        return self.entries[index]

    @gl.public.view
    def score(self, address: str) -> int:
        return self.points.get(address.lower(), 0)

    @gl.public.view
    def players_count(self) -> int:
        return len(self.players)

    @gl.public.view
    def board(self, offset: int, limit: int) -> str:
        """JSON list of [address, points] in order of first credit, at most 100 per call"""
        return json.dumps([[a, self.points[a]] for a in self.players[offset:offset + min(limit, 100)]])

    @gl.public.view
    def first_of(self, tic: int, period: str) -> int:
        """index of the entry credited for this star and period, or -1 when nobody has it yet"""
        return earlier(self.seen.get(str(tic), ""), float(period))

    @gl.public.view
    def checker_name(self, address: str) -> str:
        return self.checkers.get(address.lower(), "")
