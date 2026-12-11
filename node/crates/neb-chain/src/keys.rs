//! The keys of spec/pq-locks.md section 2: an algorithm byte and a public key, their commitment and the
//! verification of a signature. The signers of a wallet are here too, next to the verification they must agree
//! with.

use ed25519_dalek::{Signer as _, Verifier as _};
use ml_dsa::{EncodedVerifyingKey, MlDsa65};
use slh_dsa::Sha2_128s;

use crate::tx::h;

/// SLH-DSA-SHA2-128s of FIPS 205 (spec/pq-locks.md section 3).
pub const ALG_SLH_DSA: u8 = 1;
/// Ed25519 and ML-DSA-65 of FIPS 204, both required (spec/pq-locks.md section 4).
pub const ALG_ED25519_ML_DSA: u8 = 2;

pub const SLH_DSA_PUBLIC_KEY_BYTES: usize = 32;
pub const SLH_DSA_SIGNATURE_BYTES: usize = 7856;
pub const ED25519_PUBLIC_KEY_BYTES: usize = 32;
pub const ED25519_SIGNATURE_BYTES: usize = 64;
pub const ML_DSA_65_PUBLIC_KEY_BYTES: usize = 1952;
pub const ML_DSA_65_SIGNATURE_BYTES: usize = 3309;
/// The key of algorithm 2: the Ed25519 public key, then the ML-DSA-65 public key.
pub const PAIR_PUBLIC_KEY_BYTES: usize = ED25519_PUBLIC_KEY_BYTES + ML_DSA_65_PUBLIC_KEY_BYTES;
/// The signature of algorithm 2: the Ed25519 signature, then the ML-DSA-65 signature.
pub const PAIR_SIGNATURE_BYTES: usize = ED25519_SIGNATURE_BYTES + ML_DSA_65_SIGNATURE_BYTES;

/// Bytes of a public key of `alg`; `None` for an algorithm that does not exist.
pub fn public_key_len(alg: u8) -> Option<usize> {
    match alg {
        ALG_SLH_DSA => Some(SLH_DSA_PUBLIC_KEY_BYTES),
        ALG_ED25519_ML_DSA => Some(PAIR_PUBLIC_KEY_BYTES),
        _ => None,
    }
}

/// Bytes of a signature of `alg`; `None` for an algorithm that does not exist.
pub fn signature_len(alg: u8) -> Option<usize> {
    match alg {
        ALG_SLH_DSA => Some(SLH_DSA_SIGNATURE_BYTES),
        ALG_ED25519_ML_DSA => Some(PAIR_SIGNATURE_BYTES),
        _ => None,
    }
}

/// `commit(alg, public key)`: what a lock or a lock state holds of a key.
pub fn commit(alg: u8, public_key: &[u8]) -> [u8; 32] {
    h(b"key", &[&[alg], public_key])
}

/// Whether `sig` is a signature of `msg` under the key `(alg, public_key)`. False for an unknown algorithm and for
/// a key or a signature of another length than its algorithm gives.
pub fn verify(alg: u8, public_key: &[u8], msg: &[u8; 32], sig: &[u8]) -> bool {
    match alg {
        ALG_SLH_DSA => slh_dsa_verify(public_key, msg, sig),
        ALG_ED25519_ML_DSA => {
            if public_key.len() != PAIR_PUBLIC_KEY_BYTES || sig.len() != PAIR_SIGNATURE_BYTES {
                return false;
            }
            let (ed_key, ml_key) = public_key.split_at(ED25519_PUBLIC_KEY_BYTES);
            let (ed_sig, ml_sig) = sig.split_at(ED25519_SIGNATURE_BYTES);
            // Both must hold: a signature of one of the two algorithms alone is no signature of the key.
            ed25519_verify(ed_key, msg, ed_sig) && ml_dsa_verify(ml_key, msg, ml_sig)
        }
        _ => false,
    }
}

/// Ed25519 as spec/node.md section 3 defines it.
fn ed25519_verify(public_key: &[u8], msg: &[u8; 32], sig: &[u8]) -> bool {
    let (Ok(key), Ok(sig)) = (<[u8; 32]>::try_from(public_key), <[u8; 64]>::try_from(sig)) else { return false };
    ed25519_dalek::VerifyingKey::from_bytes(&key)
        .is_ok_and(|vk| vk.verify(msg, &ed25519_dalek::Signature::from_bytes(&sig)).is_ok())
}

/// `ML-DSA.Verify` of FIPS 204 for ML-DSA-65, with an empty context string.
pub fn ml_dsa_verify(public_key: &[u8], msg: &[u8], sig: &[u8]) -> bool {
    let Ok(key) = EncodedVerifyingKey::<MlDsa65>::try_from(public_key) else { return false };
    let Ok(sig) = ml_dsa::Signature::<MlDsa65>::try_from(sig) else { return false };
    ml_dsa::VerifyingKey::<MlDsa65>::decode(&key).verify_with_context(msg, &[], &sig)
}

/// `slh_verify` of FIPS 205 for SLH-DSA-SHA2-128s, with an empty context string.
pub fn slh_dsa_verify(public_key: &[u8], msg: &[u8], sig: &[u8]) -> bool {
    let Ok(key) = slh_dsa::VerifyingKey::<Sha2_128s>::try_from(public_key) else { return false };
    let Ok(sig) = slh_dsa::Signature::<Sha2_128s>::try_from(sig) else { return false };
    key.try_verify_with_context(msg, &[], &sig).is_ok()
}

/// The ML-DSA-65 public key of the 32-byte seed `seed` (ML-DSA.KeyGen_internal of FIPS 204).
pub fn ml_dsa_public(seed: &[u8; 32]) -> Vec<u8> {
    ml_dsa::SigningKey::<MlDsa65>::from_seed(&(*seed).into()).expanded_key().verifying_key().encode().to_vec()
}

/// The deterministic ML-DSA-65 signature of `msg` by the key of `seed`, with an empty context string.
pub fn ml_dsa_sign(seed: &[u8; 32], msg: &[u8]) -> Result<Vec<u8>, String> {
    let key = ml_dsa::SigningKey::<MlDsa65>::from_seed(&(*seed).into());
    let sig = key.expanded_key().sign_deterministic(msg, &[]).map_err(|e| e.to_string())?;
    Ok(sig.encode().to_vec())
}

/// The SLH-DSA-SHA2-128s key of `seed`, the 48 bytes `SK.seed || SK.prf || PK.seed` (slh_keygen_internal of
/// FIPS 205).
fn slh_dsa_key(seed: &[u8; 48]) -> slh_dsa::SigningKey<Sha2_128s> {
    slh_dsa::SigningKey::slh_keygen_internal(&seed[..16], &seed[16..32], &seed[32..])
}

/// The SLH-DSA-SHA2-128s public key of `seed`: `PK.seed || PK.root`.
pub fn slh_dsa_public(seed: &[u8; 48]) -> [u8; SLH_DSA_PUBLIC_KEY_BYTES] {
    slh_dsa_key(seed).as_ref().to_bytes().into()
}

/// The deterministic SLH-DSA-SHA2-128s signature of `msg` by the key of `seed`, with an empty context string.
pub fn slh_dsa_sign(seed: &[u8; 48], msg: &[u8]) -> Result<Vec<u8>, String> {
    let sig = slh_dsa_key(seed).try_sign_with_context(msg, &[], None).map_err(|e| e.to_string())?;
    Ok(sig.to_vec())
}

/// The key of algorithm 2 made of an Ed25519 seed and an ML-DSA-65 seed.
pub fn pair_public(ed25519_seed: &[u8; 32], ml_dsa_seed: &[u8; 32]) -> Vec<u8> {
    let ed = ed25519_dalek::SigningKey::from_bytes(ed25519_seed).verifying_key();
    [&ed.to_bytes()[..], &ml_dsa_public(ml_dsa_seed)].concat()
}

/// The signature of algorithm 2 of `msg` by the two keys of `pair_public`.
pub fn pair_sign(ed25519_seed: &[u8; 32], ml_dsa_seed: &[u8; 32], msg: &[u8; 32]) -> Result<Vec<u8>, String> {
    let ed = ed25519_dalek::SigningKey::from_bytes(ed25519_seed).sign(msg);
    Ok([&ed.to_bytes()[..], &ml_dsa_sign(ml_dsa_seed, msg)?].concat())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_signature_of_the_pair_needs_both_of_its_halves() {
        let (ed, ml, msg) = ([4u8; 32], [5u8; 32], [7u8; 32]);
        let public = pair_public(&ed, &ml);
        let sig = pair_sign(&ed, &ml, &msg).unwrap();
        assert_eq!((public.len(), sig.len()), (PAIR_PUBLIC_KEY_BYTES, PAIR_SIGNATURE_BYTES));
        assert!(verify(ALG_ED25519_ML_DSA, &public, &msg, &sig));
        assert!(!verify(ALG_ED25519_ML_DSA, &public, &[8u8; 32], &sig));
        assert!(!verify(ALG_ED25519_ML_DSA, &public[1..], &msg, &sig));
        assert!(!verify(ALG_ED25519_ML_DSA, &public, &msg, &sig[1..]));
        // A valid half next to the half of another key or of another message.
        let other = pair_sign(&[6u8; 32], &[6u8; 32], &msg).unwrap();
        let elsewhere = pair_sign(&ed, &ml, &[8u8; 32]).unwrap();
        for bad in [&other, &elsewhere] {
            let ed_only = [&sig[..64], &bad[64..]].concat();
            let ml_only = [&bad[..64], &sig[64..]].concat();
            assert!(!verify(ALG_ED25519_ML_DSA, &public, &msg, &ed_only));
            assert!(!verify(ALG_ED25519_ML_DSA, &public, &msg, &ml_only));
        }
        // One bit, in each half.
        for at in [0, 31, 32, 63, 64, 95, 96, 1000, PAIR_SIGNATURE_BYTES - 1] {
            let mut bad = sig.clone();
            bad[at] ^= 1;
            assert!(!verify(ALG_ED25519_ML_DSA, &public, &msg, &bad), "byte {at}");
        }
        // Each half of the key.
        assert!(!verify(ALG_ED25519_ML_DSA, &pair_public(&[6u8; 32], &ml), &msg, &sig));
        assert!(!verify(ALG_ED25519_ML_DSA, &pair_public(&ed, &[6u8; 32]), &msg, &sig));
    }

    #[test]
    fn an_slh_dsa_signature_verifies_and_has_the_sizes_of_the_standard() {
        let (seed, msg) = ([5u8; 48], [7u8; 32]);
        let public = slh_dsa_public(&seed);
        let sig = slh_dsa_sign(&seed, &msg).unwrap();
        assert_eq!(sig.len(), SLH_DSA_SIGNATURE_BYTES);
        assert_eq!(sig, slh_dsa_sign(&seed, &msg).unwrap(), "signing is deterministic");
        assert!(verify(ALG_SLH_DSA, &public, &msg, &sig));
        assert!(!verify(ALG_SLH_DSA, &public, &[8u8; 32], &sig));
        assert!(!verify(ALG_SLH_DSA, &slh_dsa_public(&[6u8; 48]), &msg, &sig));
        assert!(!verify(ALG_SLH_DSA, &public[1..], &msg, &sig));
        assert!(!verify(ALG_SLH_DSA, &public, &msg, &sig[1..]));
        for at in [0, 15, 16, 4000, SLH_DSA_SIGNATURE_BYTES - 1] {
            let mut bad = sig.clone();
            bad[at] ^= 1;
            assert!(!verify(ALG_SLH_DSA, &public, &msg, &bad), "byte {at}");
        }
    }

    #[test]
    fn a_key_of_one_algorithm_does_not_verify_as_the_other() {
        let msg = [7u8; 32];
        let public = slh_dsa_public(&[1u8; 48]);
        let sig = slh_dsa_sign(&[1u8; 48], &msg).unwrap();
        assert!(verify(ALG_SLH_DSA, &public, &msg, &sig));
        assert!(!verify(ALG_ED25519_ML_DSA, &public, &msg, &sig));
        assert!(!verify(0, &public, &msg, &sig));
        assert!(!verify(3, &public, &msg, &sig));
        assert_ne!(commit(ALG_SLH_DSA, &public), commit(ALG_ED25519_ML_DSA, &public));
        assert_eq!((signature_len(0), public_key_len(3)), (None, None));
    }
}
