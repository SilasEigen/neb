// Modified from experimental/ed25519-pokos of anza-xyz/cryptography (Apache-2.0):
// one SHA-512 segment over a bare 32-byte seed, proofs bound to a context.
//! Proving and verifying the seed statement with Plonky3.

use p3_koala_bear::KoalaBear;
use p3_uni_stark::{prove, verify};

use super::{
    INITIAL_STATE, Sha512Circuit, Sha512ProofSettings, Sha512SegmentChainProof,
    air::{MessageAirBundle, PUBLIC_VALUE_COUNT, Sha512RoundAir, state_public_values},
    deserialize_segment_chain_proof,
    proof_api::{Blinding, meets_minimum_verifier_policy, setup_config, validate_settings_for_proving},
    serialize_segment_chain_proof,
};
use crate::{Context, KeyHalf, Seed, seed_block};

/// The trace and public values of the seed statement, without running the prover.
pub(crate) fn build_seed_bundle(seed: &Seed) -> MessageAirBundle {
    Sha512Circuit::build_seed_air_bundle(&seed_block(seed))
}

/// Proves the seed statement under [`Sha512ProofSettings::active`].
pub(crate) fn prove_seed(seed: &Seed, context: &Context) -> Result<Vec<u8>, String> {
    prove_seed_with_settings(seed, context, Sha512ProofSettings::active())
}

/// Proves the seed statement with explicit `settings`.
///
/// The result holds the Plonky3 proof and the settings it was made with.
pub(crate) fn prove_seed_with_settings(
    seed: &Seed,
    context: &Context,
    settings: Sha512ProofSettings,
) -> Result<Vec<u8>, String> {
    validate_settings_for_proving(settings)?;
    let bundle = build_seed_bundle(seed);
    let config = setup_config(settings, context, Blinding::Fresh);
    let proof =
        prove(&config, &Sha512RoundAir::seed(), bundle.main, &bundle.final_public_values).map_err(|e| e.to_string())?;
    serialize_segment_chain_proof(&Sha512SegmentChainProof { proof, settings })
}

/// Verifies a proof under [`Sha512ProofSettings::active`].
pub(crate) fn verify_seed(proof: &[u8], key_half: &KeyHalf, context: &Context) -> bool {
    verify_seed_with_settings(proof, key_half, context, Sha512ProofSettings::active())
}

/// Verifies a proof with explicit `settings`.
///
/// Returns `false` if `settings` are below the minimum verifier policy, if the proof was
/// made with other settings, or if the Plonky3 verifier rejects it.  The verifier needs no
/// key: the AIR, including its periodic columns, is fixed and rebuilt locally.
pub(crate) fn verify_seed_with_settings(
    proof: &[u8],
    key_half: &KeyHalf,
    context: &Context,
    settings: Sha512ProofSettings,
) -> bool {
    if !meets_minimum_verifier_policy(settings) {
        return false;
    }
    let Ok(proof) = deserialize_segment_chain_proof(proof) else {
        return false;
    };
    if proof.settings != settings {
        return false;
    }
    let config = setup_config(settings, context, Blinding::Public);
    verify(&config, &Sha512RoundAir::seed(), &proof.proof, &public_values_from_key_half(key_half)).is_ok()
}

/// The public values that `key_half` stands for.
///
/// The proof exposes the round state at row 80, before the feed-forward addition, while
/// the statement gives the digest bytes.  Subtracting the initial chaining value word by
/// word modulo 2^64 turns the second into the first.
pub(crate) fn public_values_from_key_half(key_half: &KeyHalf) -> [KoalaBear; PUBLIC_VALUE_COUNT] {
    let mut state = [0_u64; 8];
    for (i, chunk) in key_half.as_chunks::<8>().0.iter().enumerate() {
        state[i] = u64::from_be_bytes(*chunk).wrapping_sub(INITIAL_STATE[i]);
    }
    state_public_values(state)
}

#[cfg(test)]
mod tests {
    use p3_field::PrimeField32;
    use p3_uni_stark::StarkGenericConfig;

    use super::*;
    use crate::key_half;

    const SEED: Seed = [7_u8; 32];
    const CONTEXT: Context = [3_u8; 32];

    #[test]
    fn default_settings_round_trip() {
        let settings = Sha512ProofSettings::default();
        let proof = prove_seed_with_settings(&SEED, &CONTEXT, settings).unwrap();
        assert!(verify_seed_with_settings(&proof, &key_half(&SEED), &CONTEXT, settings));
        let mut other = CONTEXT;
        other[31] ^= 0x80;
        assert!(!verify_seed_with_settings(&proof, &key_half(&SEED), &other, settings));
    }

    #[test]
    fn a_proof_made_with_other_settings_is_refused() {
        let mut settings = Sha512ProofSettings::active();
        settings.num_queries += 1;
        let proof = prove_seed_with_settings(&SEED, &CONTEXT, settings).unwrap();
        assert!(!verify_seed(&proof, &key_half(&SEED), &CONTEXT));
    }

    #[test]
    fn config_is_zero_knowledge() {
        let config = setup_config(Sha512ProofSettings::default(), &CONTEXT, Blinding::Fresh);
        assert_eq!(config.is_zk(), 1);
    }

    #[test]
    fn proofs_of_the_same_seed_are_randomized() {
        let first = prove_seed(&SEED, &CONTEXT).unwrap();
        let second = prove_seed(&SEED, &CONTEXT).unwrap();
        assert_ne!(first, second);
        assert!(verify_seed(&first, &key_half(&SEED), &CONTEXT));
        assert!(verify_seed(&second, &key_half(&SEED), &CONTEXT));
    }

    #[test]
    fn a_key_half_shifted_by_the_field_modulus_is_refused() {
        let proof = prove_seed(&SEED, &CONTEXT).unwrap();
        let modulus = u64::from(KoalaBear::ORDER_U32);
        // A word that moves by the field modulus keeps its residue, so only a limb-wise
        // binding of the digest tells the two statements apart.
        for word in 0..4 {
            let mut shifted = key_half(&SEED);
            let bytes = &mut shifted[word * 8..(word + 1) * 8];
            let value = u64::from_be_bytes((&*bytes).try_into().unwrap());
            bytes.copy_from_slice(&value.wrapping_add(modulus).to_be_bytes());
            assert!(!verify_seed(&proof, &shifted, &CONTEXT));
        }
    }

    #[test]
    fn statement_public_values_match_the_trace() {
        assert_eq!(public_values_from_key_half(&key_half(&SEED)), build_seed_bundle(&SEED).final_public_values);
    }
}
