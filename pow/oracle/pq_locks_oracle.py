#!/usr/bin/env python3
"""Second implementation of spec/pq-locks.md, written from the specification and the standards it names.

It recomputes every line of vectors/pq-locks.txt: the commitment of a key (section 2), the verification of an
SLH-DSA-SHA2-128s signature (section 3, FIPS 205), the lengths and the Ed25519 half of a signature of algorithm 2
(section 4, RFC 8032), the message `auth` (section 5) and the address of a type 3 lock (section 8). It shares no
code with the node. The ML-DSA-65 half of algorithm 2 is that of FIPS 204 and is not verified here: for such a
line this script only says when the signature must be refused. The node checks ML-DSA-65 and SLH-DSA-SHA2-128s
against the vectors of NIST in `node/crates/neb-chain/tests`.

    python3 -I pow/oracle/pq_locks_oracle.py --check vectors/pq-locks.txt

The exit code is 0 when every line matches, 1 on a mismatch or a malformed file, 2 on a usage error.
"""
import hashlib
import importlib.util
import os
import sys


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


blake3 = _load_module("primitives", os.path.join(os.path.dirname(os.path.abspath(__file__)), "primitives.py")).blake3

PUBLIC_KEY_BYTES = {1: 32, 2: 1984}
SIGNATURE_BYTES = {1: 7856, 2: 3373}
CHARSET = "qpzry9x8gf2tvdw0s3jn54khce6mua7l"
BECH32M = 0x2BC830A3


def h(tag, *parts):
    """H of spec/node.md section 3: BLAKE3 over the tag and the parts, with no separator."""
    return blake3(tag.encode() + b"".join(parts))


def commit(alg, public_key):
    return h("key", bytes([alg]), public_key)


# SLH-DSA-SHA2-128s, verification only (FIPS 205, algorithms 4, 5, 8, 11, 13, 17, 20 and 24; section 11.2.1).
N, HP, D, A, K, WOTS_LEN = 16, 9, 7, 12, 14, 35
WOTS_HASH, WOTS_PK, TREE, FORS_TREE, FORS_ROOTS = 0, 1, 2, 3, 4


class Adrs:
    """An address, kept in its compressed form: layer, tree, type, then three 32-bit words."""

    def __init__(self, layer=0, tree=0):
        self.layer, self.tree, self.kind, self.words = layer, tree, 0, [0, 0, 0]

    def set_type(self, kind, keypair=0):
        self.kind, self.words = kind, [keypair, 0, 0]

    def bytes(self):
        return bytes([self.layer]) + self.tree.to_bytes(8, "big") + bytes([self.kind]) + b"".join(
            w.to_bytes(4, "big") for w in self.words)


def slh_t(pk_seed, adrs, data):
    """F, H and T_l of the SHA2 sets of security category 1."""
    return hashlib.sha256(pk_seed + bytes(64 - N) + adrs.bytes() + data).digest()[:N]


def base_2b(data, b, count):
    total = int.from_bytes(data, "big")
    bits = 8 * len(data)
    return [(total >> (bits - b * (i + 1))) & ((1 << b) - 1) for i in range(count)]


def tree_root(pk_seed, adrs, node, index, path):
    """Climbs from `node`, of index `index` at height 0, with the authentication path `path`."""
    adrs.words[2] = index
    for height, sibling in enumerate(path):
        adrs.words[1] = height + 1
        adrs.words[2] >>= 1
        node = slh_t(pk_seed, adrs, node + sibling if (index >> height) % 2 == 0 else sibling + node)
    return node


def wots_pk_from_sig(sig, m, pk_seed, adrs):
    msg = base_2b(m, 4, 32)
    csum = sum(15 - v for v in msg) << 4
    msg += base_2b(csum.to_bytes(2, "big"), 4, 3)
    ends = b""
    for i in range(WOTS_LEN):
        adrs.words[1] = i
        x = sig[N * i : N * i + N]
        for j in range(msg[i], 15):
            adrs.words[2] = j
            x = slh_t(pk_seed, adrs, x)
        ends += x
    adrs.set_type(WOTS_PK, adrs.words[0])
    return slh_t(pk_seed, adrs, ends)


def verify_slh_dsa(public_key, m, sig):
    """slh_verify with an empty context string."""
    if len(public_key) != 2 * N or len(sig) != SIGNATURE_BYTES[1]:
        return False
    pk_seed, pk_root = public_key[:N], public_key[N:]
    r, sig_fors, sig_ht = sig[:N], sig[N : N + K * (A + 1) * N], sig[N + K * (A + 1) * N :]
    inner = hashlib.sha256(r + pk_seed + pk_root + b"\x00\x00" + m).digest()
    digest = hashlib.sha256(r + pk_seed + inner + (0).to_bytes(4, "big")).digest()[:30]  # MGF1, one block
    idx_tree = int.from_bytes(digest[21:28], "big") % (1 << 54)
    idx_leaf = int.from_bytes(digest[28:30], "big") % (1 << HP)

    adrs = Adrs(0, idx_tree)
    adrs.set_type(FORS_TREE, idx_leaf)
    roots = b""
    for i, index in enumerate(base_2b(digest[:21], A, K)):
        part = sig_fors[i * (A + 1) * N : (i + 1) * (A + 1) * N]
        adrs.words[1], adrs.words[2] = 0, (i << A) + index
        leaf = slh_t(pk_seed, adrs, part[:N])
        roots += tree_root(pk_seed, adrs, leaf, (i << A) + index, [part[N * j : N * j + N] for j in range(1, A + 1)])
    adrs.set_type(FORS_ROOTS, idx_leaf)
    node = slh_t(pk_seed, adrs, roots)

    for layer in range(D):
        part = sig_ht[layer * (HP + WOTS_LEN) * N : (layer + 1) * (HP + WOTS_LEN) * N]
        adrs = Adrs(layer, idx_tree)
        adrs.set_type(WOTS_HASH, idx_leaf)
        leaf = wots_pk_from_sig(part[: WOTS_LEN * N], node, pk_seed, adrs)
        adrs.set_type(TREE)
        path = [part[N * j : N * j + N] for j in range(WOTS_LEN, WOTS_LEN + HP)]
        node = tree_root(pk_seed, adrs, leaf, idx_leaf, path)
        idx_leaf, idx_tree = idx_tree % (1 << HP), idx_tree >> HP
    return node == pk_root


# Ed25519, verification only (RFC 8032, section 5.1.7).
P = 2**255 - 19
L = 2**252 + 27742317777372353535851937790883648493
ED_D = -121665 * pow(121666, P - 2, P) % P


def _ed_add(a, b):
    (x1, y1, z1, t1), (x2, y2, z2, t2) = a, b
    e, f = (y1 - x1) * (y2 - x2) % P, (y1 + x1) * (y2 + x2) % P
    g, k = 2 * t1 * t2 * ED_D % P, 2 * z1 * z2 % P
    return ((f - e) * (k - g) % P, (k + g) * (f + e) % P, (k - g) * (k + g) % P, (f - e) * (f + e) % P)


def _ed_mul(s, point):
    q = (0, 1, 1, 0)
    while s:
        if s & 1:
            q = _ed_add(q, point)
        point, s = _ed_add(point, point), s >> 1
    return q


def _ed_point(data):
    y = int.from_bytes(data, "little")
    sign, y = y >> 255, y & ((1 << 255) - 1)
    if y >= P:
        return None
    x2 = (y * y - 1) * pow(ED_D * y * y + 1, P - 2, P) % P
    x = pow(x2, (P + 3) // 8, P)
    if (x * x - x2) % P:
        x = x * pow(2, (P - 1) // 4, P) % P
    if (x * x - x2) % P or (x == 0 and sign):
        return None
    if x & 1 != sign:
        x = P - x
    return (x, y, 1, x * y % P)


def verify_ed25519(public_key, m, sig):
    a, r, s = _ed_point(public_key), _ed_point(sig[:32]), int.from_bytes(sig[32:], "little")
    if a is None or r is None or s >= L:
        return False
    k = int.from_bytes(hashlib.sha512(sig[:32] + public_key + m).digest(), "little") % L
    (x1, y1, z1, _), (x2, y2, z2, _) = _ed_mul(s, _ed_point(_BASE)), _ed_add(r, _ed_mul(k, a))
    return (x1 * z2 - x2 * z1) % P == 0 and (y1 * z2 - y2 * z1) % P == 0


_BASE = (4 * pow(5, P - 2, P) % P).to_bytes(32, "little")


def auth(chain_id, txid, form, lock_type, lock_data, total, extra):
    return h("auth", chain_id, txid, bytes([form]), bytes([lock_type]), lock_data, total.to_bytes(16, "little"), extra)


def _polymod(values):
    chk = 1
    for v in values:
        top = chk >> 25
        chk = ((chk & 0x1FFFFFF) << 5) ^ v
        for i, g in enumerate((0x3B6A57B2, 0x26508E6D, 0x1EA119FA, 0x3D4233DD, 0x2A1462B3)):
            if (top >> i) & 1:
                chk ^= g
    return chk


def keyed_address(lock_data, prefix="neb"):
    """Section 8: bech32m of 0x03 || lock_data."""
    acc = bits = 0
    data = []
    for byte in b"\x03" + lock_data:
        acc = (acc << 8) | byte
        bits += 8
        while bits >= 5:
            bits -= 5
            data.append((acc >> bits) & 31)
    if bits:
        data.append((acc << (5 - bits)) & 31)
    expanded = [ord(c) >> 5 for c in prefix] + [0] + [ord(c) & 31 for c in prefix]
    mod = _polymod(expanded + data + [0] * 6) ^ BECH32M
    return prefix + "1" + "".join(CHARSET[v] for v in data + [(mod >> (5 * (5 - i))) & 31 for i in range(6)])


def check_line(fields):
    """The error of one line of the file, or None."""
    kind = fields[0]
    if kind == "commit" and len(fields) == 4:
        alg, public_key = int(fields[1]), bytes.fromhex(fields[2])
        if PUBLIC_KEY_BYTES.get(alg) != len(public_key):
            return "the public key has not the length of its algorithm"
        return None if commit(alg, public_key).hex() == fields[3] else "commitment"
    if kind == "address" and len(fields) == 3:
        return None if keyed_address(bytes.fromhex(fields[1])) == fields[2] else "address"
    if kind == "auth" and len(fields) == 9:
        extra = b"" if fields[7] == "-" else bytes.fromhex(fields[7])
        got = auth(bytes.fromhex(fields[1]), bytes.fromhex(fields[2]), int(fields[3]), int(fields[4]),
                   bytes.fromhex(fields[5]), int(fields[6]), extra)
        return None if got.hex() == fields[8] else "auth"
    if kind == "sig" and len(fields) == 6:
        alg, public_key, m, sig = int(fields[1]), bytes.fromhex(fields[2]), bytes.fromhex(fields[3]), bytes.fromhex(fields[4])
        said = fields[5] == "1"
        if PUBLIC_KEY_BYTES.get(alg) != len(public_key) or SIGNATURE_BYTES[alg] != len(sig):
            return "a key or a signature of another length is accepted" if said else None
        if alg == 1:
            got = verify_slh_dsa(public_key, m, sig)
            return None if got == said else "verification says %d" % got
        # algorithm 2: both halves are required, and this script verifies the first
        if said and not verify_ed25519(public_key[:32], m, sig[:64]):
            return "accepted with an Ed25519 half that does not verify"
        return None
    return "unknown line"


def check(path):
    with open(path, encoding="ascii") as file:
        lines = file.read().splitlines()
    if not lines or lines[0] != "neb-pq-lock-vectors 2":
        print("not a file of key lock vectors")
        return 1
    counts, bad = {}, 0
    for number, line in enumerate(lines[1:], start=2):
        # a signature may be empty: keep the empty field
        fields = line.split(" ")
        try:
            error = check_line(fields)
        except ValueError as e:
            error = str(e)
        if error:
            bad += 1
            print("line %d (%s): %s" % (number, fields[0], error))
        counts[fields[0]] = counts.get(fields[0], 0) + 1
    print(", ".join("%d %s" % (n, k) for k, n in sorted(counts.items())) + ": %d mismatch%s" % (bad, "" if bad == 1 else "es"))
    return 1 if bad else 0


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "--check":
        print(__doc__)
        sys.exit(2)
    sys.exit(check(sys.argv[2]))
