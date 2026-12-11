// Modified from experimental/ed25519-pokos of anza-xyz/cryptography (Apache-2.0).
mod air;
#[cfg(test)]
mod attack_tests;
mod circuit;
mod constants;
mod ops;
mod private_seed_chain;
mod proof_api;
mod trace;

pub(crate) use air::{AIR_WIDTH, SEGMENT_ROWS};
pub(crate) use circuit::Sha512Circuit;
pub(crate) use constants::INITIAL_STATE;
pub(crate) use private_seed_chain::{prove_seed, verify_seed};
use proof_api::{
    Sha512ProofSettings, Sha512SegmentChainProof, deserialize_segment_chain_proof, serialize_segment_chain_proof,
};
