//! What a node checks around the proof, with ordinary arithmetic.
//!
//! A type 1 lock is `BLAKE3(public key)`, and the public key is
//! `clamp(SHA512(seed)[0..32]) * B` (RFC 8032).  Whoever reveals the key half lets anyone
//! recompute the lock, and the signing scalar with it: the chain rules decide when that is
//! safe (spec/pq-locks.md section 6.2).

use curve25519_dalek::EdwardsPoint;

use crate::{KeyHalf, Seed, key_half};

/// The lock data of the type 1 lock whose key half is `key_half`.
#[must_use]
pub fn lock_of_key_half(key_half: &KeyHalf) -> [u8; 32] {
    let public_key = EdwardsPoint::mul_base_clamped(*key_half).compress();
    *blake3::hash(public_key.as_bytes()).as_bytes()
}

/// The lock data of the type 1 lock a wallet derives from `seed`.
#[must_use]
pub fn lock_of_seed(seed: &Seed) -> [u8; 32] {
    lock_of_key_half(&key_half(seed))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{prove, verify};

    const SEED: Seed = [7_u8; 32];

    #[test]
    fn the_lock_matches_the_wallet_derivation() {
        for seed in [[0_u8; 32], SEED, [0xff; 32]] {
            let public_key = ed25519_dalek::SigningKey::from_bytes(&seed).verifying_key();
            assert_eq!(lock_of_seed(&seed), *blake3::hash(public_key.as_bytes()).as_bytes());
        }
    }

    #[test]
    fn knowing_the_key_half_is_not_enough() {
        // Someone who recovered the key half of SEED, but not the seed, tries the proof of a
        // seed of their own.
        let context = [3_u8; 32];
        let forged = prove(&[9_u8; 32], &context).unwrap();
        assert!(!verify(&forged, &key_half(&SEED), &context));
    }
}
