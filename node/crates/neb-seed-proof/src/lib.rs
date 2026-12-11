// Modified from experimental/ed25519-pokos of anza-xyz/cryptography (Apache-2.0):
// the statement is the RFC 8032 key expansion of a bare 32-byte seed, bound to a context.
//! Proof of knowledge of an Ed25519 seed, for keys expanded as in RFC 8032.
//!
//! A wallet that follows RFC 8032 keeps a 32-byte seed.  Its signing scalar is the clamped
//! first half of `SHA512(seed)`.  This crate proves, in zero knowledge, that the prover
//! knows a seed whose SHA-512 digest starts with 32 given bytes:
//!
//! ```text
//! witness:    seed                       (32 bytes, stays secret)
//! statement:  key_half = SHA512(seed)[0..32]
//!             context                    (32 bytes chosen by the caller)
//! ```
//!
//! The second half of the digest is not revealed.  The proof is a Plonky3 STARK over one
//! SHA-512 compression; it rests on hash functions only.  `context` is absorbed first by
//! the Fiat-Shamir transcript, so a proof is only valid for the context it was made for.
//!
//! What follows the hash is checked outside the proof, with ordinary arithmetic: see
//! [`neb`] for the scalar, the public key and the address lock.
//!
//! The settings target 100 bits of conjectured security (Plonky3's estimator).

use sha2::{Digest, Sha512};

pub mod neb;
mod sha512;

/// Byte length of an Ed25519 seed.
pub const SEED_LEN: usize = 32;

/// A 32-byte Ed25519 seed.
pub type Seed = [u8; SEED_LEN];

/// The first 32 bytes of `SHA512(seed)`: the signing scalar before clamping.
pub type KeyHalf = [u8; 32];

/// The 32 bytes a proof is bound to.
pub type Context = [u8; 32];

/// Number of 64-bit words in one 128-byte SHA-512 block.
pub(crate) const FIXED_BLOCK_WORDS: usize = 16;

/// Number of 64-bit words the seed takes at the start of the block.
pub(crate) const SEED_WORDS: usize = SEED_LEN / 8;

/// Rows of the proof's trace.
pub const TRACE_ROWS: usize = sha512::SEGMENT_ROWS.next_power_of_two();

/// Columns of the proof's trace.
pub const TRACE_COLS: usize = sha512::AIR_WIDTH;

/// The public half of the key expansion of `seed`.
pub fn key_half(seed: &Seed) -> KeyHalf {
    let digest = Sha512::digest(seed);
    let mut half = [0_u8; 32];
    half.copy_from_slice(&digest[..32]);
    half
}

/// Proves knowledge of `seed` for the statement `(key_half(seed), context)`.
///
/// # Errors
///
/// Returns the prover's message if Plonky3 fails.
pub fn prove(seed: &Seed, context: &Context) -> Result<Vec<u8>, String> {
    sha512::prove_seed(seed, context)
}

/// Whether `proof` shows knowledge of a seed whose key half is `key_half`, for `context`.
///
/// The bytes come from the network.  A proof that makes the verifier panic is refused like
/// any other invalid proof: every node runs this code and reaches the same answer.
#[must_use]
pub fn verify(proof: &[u8], key_half: &KeyHalf, context: &Context) -> bool {
    std::panic::catch_unwind(|| sha512::verify_seed(proof, key_half, context)).unwrap_or(false)
}

/// The single padded SHA-512 block of a 32-byte message.
///
/// ```text
/// [seed: 32 bytes] [0x80] [zeros] [bit length = 256: 8 bytes]
/// ```
pub(crate) fn seed_block(seed: &Seed) -> [u8; 128] {
    let mut block = [0_u8; 128];
    block[..SEED_LEN].copy_from_slice(seed);
    block[SEED_LEN] = 0x80;
    block[120..].copy_from_slice(&((SEED_LEN as u64) * 8).to_be_bytes());
    block
}

/// Parses a 128-byte SHA-512 block into 16 big-endian 64-bit words.
pub(crate) fn block_words(block: [u8; 128]) -> [u64; FIXED_BLOCK_WORDS] {
    let mut words = [0_u64; FIXED_BLOCK_WORDS];
    for (word, chunk) in words.iter_mut().zip(block.as_chunks::<8>().0) {
        *word = u64::from_be_bytes(*chunk);
    }
    words
}

#[cfg(test)]
mod tests {
    use super::*;

    const SEED: Seed = [7_u8; SEED_LEN];
    const CONTEXT: Context = [3_u8; 32];

    #[test]
    fn a_proof_verifies_for_its_statement() {
        let proof = prove(&SEED, &CONTEXT).unwrap();
        assert!(verify(&proof, &key_half(&SEED), &CONTEXT));
    }

    #[test]
    fn proofs_verify_for_seeds_of_every_shape() {
        let counting: Seed = core::array::from_fn(|i| (i * 37 + 11) as u8);
        for seed in [[0_u8; SEED_LEN], [0xff; SEED_LEN], counting] {
            let proof = prove(&seed, &CONTEXT).unwrap();
            assert!(verify(&proof, &key_half(&seed), &CONTEXT));
            assert!(!verify(&proof, &key_half(&SEED), &CONTEXT));
        }
    }

    #[test]
    fn a_proof_is_refused_for_another_key_half() {
        let proof = prove(&SEED, &CONTEXT).unwrap();
        assert!(!verify(&proof, &key_half(&[9_u8; SEED_LEN]), &CONTEXT));
        for byte in 0..32 {
            let mut half = key_half(&SEED);
            half[byte] ^= 1;
            assert!(!verify(&proof, &half, &CONTEXT), "byte {byte}");
        }
    }

    #[test]
    fn a_proof_is_refused_for_another_context() {
        let proof = prove(&SEED, &CONTEXT).unwrap();
        for byte in 0..32 {
            let mut context = CONTEXT;
            context[byte] ^= 1;
            assert!(!verify(&proof, &key_half(&SEED), &context), "byte {byte}");
        }
    }

    #[test]
    fn a_damaged_proof_is_refused() {
        let proof = prove(&SEED, &CONTEXT).unwrap();
        let half = key_half(&SEED);
        // One bit flipped at positions spread over the whole proof.
        for position in (0..proof.len()).step_by(proof.len() / 199) {
            let mut damaged = proof.clone();
            damaged[position] ^= 1;
            assert!(!verify(&damaged, &half, &CONTEXT), "position {position}");
        }
        assert!(!verify(&proof[..proof.len() - 1], &half, &CONTEXT));
        assert!(!verify(&[], &half, &CONTEXT));
        let mut longer = proof.clone();
        longer.push(0);
        assert!(!verify(&longer, &half, &CONTEXT));
    }

    #[test]
    fn the_block_is_the_padding_of_a_32_byte_message() {
        let words = block_words(seed_block(&SEED));
        assert_eq!(words[..SEED_WORDS], [0x0707_0707_0707_0707; SEED_WORDS]);
        assert_eq!(words[SEED_WORDS], 0x8000_0000_0000_0000);
        assert!(words[SEED_WORDS + 1..15].iter().all(|word| *word == 0));
        assert_eq!(words[15], 256);
    }

    #[test]
    fn the_circuit_block_hashes_to_the_same_digest_as_sha512() {
        let trace = sha512::Sha512Circuit::compress_block(&sha512::INITIAL_STATE, &seed_block(&SEED));
        let mut half = [0_u8; 32];
        for (i, chunk) in half.as_chunks_mut::<8>().0.iter_mut().enumerate() {
            *chunk = sha512::INITIAL_STATE[i].wrapping_add(trace.round_states[80][i]).to_be_bytes();
        }
        assert_eq!(half, key_half(&SEED));
    }
}
