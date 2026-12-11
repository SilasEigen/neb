# Key locks: lock type 3 and the key of a lock

This document is normative. It extends `spec/node.md` sections 3, 5 and 6 from a height `pq_from`, one of the chain parameters of a network like the heights of `spec/combined-ticket.md` and of the late rule (`spec/node.md` section 6.2). The main network sets block 41940 and the third test network block 9000, each the height of its late rule; the test network of `--testnet` sets none. Below `pq_from`, and on a network that sets no height, nothing of this document applies and a block that uses it is invalid.

## 1. Summary

- An output may carry a lock of type 3, spent by an SLH-DSA signature, or by an Ed25519 signature and an ML-DSA-65 signature that are both required.
- A lock of type 1 or 3 can change its key. The chain keeps, for each lock that did, the key that spends it now: the address stays the same.
- The owner of a type 1 lock can close it to Ed25519 signatures, then attach a key of the algorithms above to it with a proof of knowledge of the 32-byte seed its Ed25519 key was expanded from. The seed is not revealed.
- One signature covers every input of a transaction that spends the same lock.

Type 2 locks, the coinbase rules and the format of a transaction are unchanged.

## 2. Keys

A key is an algorithm byte and a public key of the length of its algorithm. Its commitment is

```
commit(alg, public key) = H("key", alg, public key)
```

with the `H` of `spec/node.md` section 3; `key` and `auth` (section 5) are added to its tags.

| alg | Algorithm | Public key | Signature |
|---|---|---|---|
| 1 | SLH-DSA-SHA2-128s (section 3) | 32 bytes | 7,856 bytes |
| 2 | Ed25519 and ML-DSA-65 (section 4) | 1,984 bytes | 3,373 bytes |

Any other algorithm byte is invalid. Every signature of this document is over the 32-byte message `auth` of section 5.

## 3. Algorithm 1: SLH-DSA-SHA2-128s

`slh_verify` of FIPS 205 (algorithm 24 of the standard) for the parameter set SLH-DSA-SHA2-128s, with an empty context string, on the public key (32 bytes, `PK.seed || PK.root`), the message `auth` and the signature (7,856 bytes). A public key or a signature of another length is invalid.

A key of this algorithm keeps no count of its signatures. Its security rests on the hash function alone.

## 4. Algorithm 2: Ed25519 and ML-DSA-65

The public key is `Ed25519 public key (32) || ML-DSA-65 public key (1,952)` and the signature is `Ed25519 signature (64) || ML-DSA-65 signature (3,309)`. Both of these must hold:

1. the first 64 bytes are a valid Ed25519 signature (`spec/node.md` section 3) of `auth` for the Ed25519 public key;
2. `ML-DSA.Verify` of FIPS 204 (algorithm 3 of the standard) for the parameter set ML-DSA-65, with an empty context string, accepts the ML-DSA-65 public key (`pkEncode`), the message `auth` and the remaining 3,309 bytes (`sigEncode`).

A public key or a signature of another length, or that a standard does not decode, is invalid. A forgery therefore needs a forgery of each of the two signatures.

Signing is not a consensus rule. The Ed25519 key of a pair must not be the key of a type 1 lock that was or will be attached: section 6.2 publishes the signing scalar of such a key.

## 5. Locks, lock states and the message

**Lock type 3**: `lock_data = commit(alg, public key)` of the first key of the lock. From `pq_from` on, an output of an ordinary transaction or of a coinbase may have the lock type 1, 2 or 3.

**Lock state.** The chain state holds a table from `(lock_type, lock_data)`, for the lock types 1 and 3, to one of

- `closed(c)`: the lock was closed in the block of height `c` (type 1 only);
- `key(K)`: the 32-byte commitment of the key that spends the lock.

A type 1 lock without an entry is open: Ed25519 spends it, as before `pq_from`. The **current key** of a lock is the `K` of its `key(K)` entry; for a type 3 lock without an entry it is its `lock_data`. A type 1 lock that is open or closed has no current key.

**Message.** For a transaction, a lock that some of its inputs spend and a form (section 6):

```
auth = H("auth", chain_id, txid, form, lock_type, lock_data, LE128(total), extra)
```

`form` is the form byte, `total` is the sum of the amounts of all the inputs of the transaction whose spent output has that lock type and lock data, as a 128-bit little-endian integer, and `extra` is the 32-byte commitment that the form carries, or nothing. `txid` commits to every input and output, so `auth` is bound to one chain, one transaction, one lock and the amount taken from it.

## 6. Witness forms

Below, an input *of a lock* is an input whose spent output has that lock type and lock data. In a transaction, the first input of a lock of type 1 or 3 decides how all the inputs of that lock are authorized:

- when its witness is 96 bytes long, the lock has type 1 and is open: every input of the lock carries its own 96-byte witness, checked as in `spec/node.md` section 5.2;
- otherwise its witness is one of the forms below, valid for the state of the lock, and every later input of the lock has an **empty** witness.

Any other witness is invalid. A form is one byte followed by its fields; a witness with bytes left over, or too short, is invalid.

| Form | Name | Fields | Valid when the lock is |
|---|---|---|---|
| 1 | close | Ed25519 public key (32), signature (64) | type 1, open |
| 2 | attach | key half (32), commitment (32), proof | type 1, `closed(c)`, in a block of height `c + 100` or more |
| 3 | spend | alg (1), public key, signature | type 1 or 3, with a current key |
| 4 | rotate | alg (1), public key, commitment (32), signature | type 1 or 3, with a current key |

### 6.1 Close

`BLAKE3(public key)` equals `lock_data` and the signature is a valid Ed25519 signature (`spec/node.md` section 3) of `auth` for that key. Effect: the state of the lock becomes `closed(h)`, `h` being the height of the block. A closed lock refuses Ed25519; its outputs stay unspent until a key is attached.

### 6.2 Attach

The key half is the first 32 bytes of the SHA-512 digest of the seed of an Ed25519 key (RFC 8032, section 5.1.5). The node checks, without the proof:

- the public key is `[clamp(key half)] B`, the scalar multiplication of the base point by the clamped key half as RFC 8032 defines it, and `BLAKE3` of its 32-byte encoding equals `lock_data`;

and with the proof of section 7:

- the proof verifies for the statement `(key half, context = auth)`, with `extra` the commitment.

Effect: the state of the lock becomes `key(commitment)`. The commitment is 32 bytes chosen by the owner, the `commit` of the key that spends the lock from the next block on.

The key half gives the Ed25519 signing scalar of the lock to everyone. This is why the lock must be closed first, and why the attach waits 100 blocks: a reorganisation removes at most 60 (`spec/node.md` section 6.5), so the block that closed the lock cannot leave the chain of a node once the key half is public. A key whose lock was attached on one network is exposed on every other network where the same lock is open, and in every type 2 lock that lists it.

### 6.3 Spend

`commit(alg, public key)` equals the current key of the lock, and the signature verifies for `auth` under the algorithm. No effect on the lock state.

### 6.4 Rotate

As a spend, with `extra` the commitment. Effect: the state of the lock becomes `key(commitment)`. The owner of a lock moves it to another key, of either algorithm, this way.

### 6.5 Order

The transactions of a block are checked against the table as it stood before the block, like the unspent outputs (`spec/node.md` section 6.4). The effects are then applied in the order of the block, transaction by transaction and input by input; when several change the same lock, the last one stands. Disconnecting the block restores the entries it replaced.

A transaction that was valid for a block can therefore become invalid for the next one when the state of one of its locks changed. Checking the form of a witness against the table again costs a few hashes; the signatures and the proofs do not depend on the table.

## 7. Proof of knowledge of a seed

Statement: the prover knows 32 bytes `seed` such that the first 32 bytes of `SHA-512(seed)` are the key half, for a 32-byte context. The second half of the digest and the seed are not revealed.

The proof is a STARK of one SHA-512 compression over the block `seed || 0x80 || zeros || 256 as a 64-bit big-endian integer`, the padding of a 32-byte message. The crate `node/crates/neb-seed-proof` is the definition of the proof and of its verification, as `pow/ref` is that of the proof of work: Plonky3 0.8.0 (`p3-uni-stark`), the KoalaBear field with its degree 4 extension, FRI with a blowup of 2^9, 10 queries, a final polynomial of 2^6 coefficients, folding arity up to 2^4 and 12 bits of grinding at each of its three sites, Merkle trees and transcript on Keccak-256, hiding commitments. The transcript starts with the label `neb-seed-proof/v0`, a zero byte, the 64-bit integer 1 and the context. A proof made with other settings is invalid. The estimator of Plonky3 gives these settings 100 bits of conjectured soundness.

A proof is about 58,000 bytes; it fits the limit of a transaction (`spec/node.md` section 5.4).

## 8. Addresses

The address of a type 1 lock is unchanged. The address of a type 3 lock is the bech32m encoding, under the same prefix, of the 33 bytes `0x03 || lock_data`: 63 characters, which start with `neb1q`. A wallet that only knows type 1 refuses it for its length.

## 9. Sizes

| Payment, 1 input and 2 outputs | Witness | Transaction |
|---|---|---|
| Ed25519 (type 1) | 96 | 218 |
| Ed25519 and ML-DSA-65 | 5,359 | 5,483 |
| SLH-DSA-SHA2-128s | 7,890 | 8,014 |

A further input of the same lock adds 37 bytes, whatever the algorithm.

## 10. Not defined here

- A height from which Ed25519 is refused for every type 1 lock. Until then an open type 1 lock is as exposed as its Ed25519 key.
- Type 2 locks keep Ed25519 keys.
