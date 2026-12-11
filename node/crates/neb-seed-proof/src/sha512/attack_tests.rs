//! Attempts to get a false statement or a damaged proof past the verifier.

use std::panic::{AssertUnwindSafe, catch_unwind};

use p3_field::PrimeCharacteristicRing;
use p3_koala_bear::KoalaBear;
use p3_matrix::dense::RowMajorMatrix;
use p3_uni_stark::prove;

use super::air::Sha512RoundAir;
use super::private_seed_chain::{build_seed_bundle, prove_seed, public_values_from_key_half, verify_seed};
use super::proof_api::{Blinding, setup_config};
use super::{AIR_WIDTH, SEGMENT_ROWS, Sha512ProofSettings, Sha512SegmentChainProof, serialize_segment_chain_proof};
use crate::{Context, Seed, key_half};

const OWNER: Seed = [7_u8; 32];
const THIEF: Seed = [9_u8; 32];
const CONTEXT: Context = [3_u8; 32];

/// Runs the real prover on a trace and public values that need not be honest.
///
/// `None` when the prover itself refuses: its debug checks stop on a broken constraint.
fn prove_anyway(main: RowMajorMatrix<KoalaBear>, public_values: &[KoalaBear]) -> Option<Vec<u8>> {
    let settings = Sha512ProofSettings::active();
    catch_unwind(AssertUnwindSafe(|| {
        let config = setup_config(settings, &CONTEXT, Blinding::Fresh);
        let proof = prove(&config, &Sha512RoundAir::seed(), main, public_values).ok()?;
        serialize_segment_chain_proof(&Sha512SegmentChainProof { proof, settings }).ok()
    }))
    .ok()
    .flatten()
}

/// Whether the forgery, if the prover produced one, is refused for the owner's key half.
fn refused(name: &str, forgery: Option<Vec<u8>>) -> bool {
    match forgery {
        None => {
            println!("{name}: the prover refused to build it");
            true
        }
        Some(proof) => {
            let accepted = verify_seed(&proof, &key_half(&OWNER), &CONTEXT);
            println!("{name}: proof built, verifier accepted = {accepted}");
            !accepted
        }
    }
}

#[test]
fn false_statements_do_not_verify() {
    let owner_public = public_values_from_key_half(&key_half(&OWNER));
    let owner_main = build_seed_bundle(&OWNER).main;
    let thief_main = build_seed_bundle(&THIEF).main;
    let final_row = (SEGMENT_ROWS - 1) * AIR_WIDTH;

    // The thief's honest trace, announced with the owner's key half.
    assert!(refused("thief trace, owner public values", prove_anyway(thief_main.clone(), &owner_public)));

    // The thief's trace with the owner's whole final row grafted on.
    let mut grafted = thief_main.clone();
    grafted.values[final_row..final_row + AIR_WIDTH]
        .copy_from_slice(&owner_main.values[final_row..final_row + AIR_WIDTH]);
    assert!(refused("owner final row grafted on the thief trace", prove_anyway(grafted, &owner_public)));

    // The owner's rounds on top of the thief's seed rows.
    let mut spliced = owner_main.clone();
    spliced.values[..4 * AIR_WIDTH].copy_from_slice(&thief_main.values[..4 * AIR_WIDTH]);
    assert!(refused("thief seed rows under the owner rounds", prove_anyway(spliced, &owner_public)));

    // The owner's trace moved down by one row, so the segment starts late.
    let mut shifted = owner_main.clone();
    shifted.values.rotate_right(AIR_WIDTH);
    assert!(refused("owner trace shifted by one row", prove_anyway(shifted, &owner_public)));

    // An empty trace: nothing computed at all.
    let empty = RowMajorMatrix::new(vec![KoalaBear::ZERO; owner_main.values.len()], AIR_WIDTH);
    assert!(refused("all-zero trace", prove_anyway(empty, &owner_public)));
}

/// A small deterministic generator, so a failure can be replayed.
struct XorShift(u64);

impl XorShift {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, bound: usize) -> usize {
        (self.next() % bound as u64) as usize
    }
}

fn damage(proof: &[u8], rng: &mut XorShift) -> Vec<u8> {
    let mut bytes = proof.to_vec();
    let len = bytes.len();
    match rng.below(7) {
        0 => {
            for _ in 0..=rng.below(8) {
                let at = rng.below(len);
                bytes[at] = rng.next() as u8;
            }
        }
        1 => bytes.truncate(rng.below(len)),
        2 => {
            // A length or index field replaced by an extreme value.
            let value = [0, 1, u64::MAX, 1 << 32, 1 << 20, rng.next()][rng.below(6)];
            let at = rng.below(len - 8);
            bytes[at..at + 8].copy_from_slice(&value.to_le_bytes());
        }
        3 => {
            let at = rng.below(len - 64);
            bytes.drain(at..at + 1 + rng.below(63));
        }
        4 => {
            let at = rng.below(len);
            let extra: Vec<u8> = (0..=rng.below(63)).map(|_| rng.next() as u8).collect();
            bytes.splice(at..at, extra);
        }
        5 => {
            let (a, b) = (rng.below(len - 32), rng.below(len - 32));
            for i in 0..32 {
                bytes.swap(a + i, b + i);
            }
        }
        _ => {
            // Field elements moved to another encoding of the same residue.
            let at = rng.below(len / 4 - 1) * 4;
            let word = u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
            bytes[at..at + 4].copy_from_slice(&word.wrapping_add(0x7f00_0001).to_le_bytes());
        }
    }
    bytes
}

#[test]
fn damaged_proofs_never_verify_and_never_panic() {
    let proof = prove_seed(&OWNER, &CONTEXT).unwrap();
    let half = key_half(&OWNER);
    let mut rng = XorShift(0x9e37_79b9_7f4a_7c15);
    let (mut tried, mut accepted, mut panicked) = (0, Vec::new(), Vec::new());
    for round in 0..4000 {
        let damaged = damage(&proof, &mut rng);
        if damaged == proof {
            continue;
        }
        tried += 1;
        match catch_unwind(|| verify_seed(&damaged, &half, &CONTEXT)) {
            Ok(false) => {}
            Ok(true) => accepted.push(round),
            Err(_) => panicked.push(round),
        }
    }
    println!("damaged proofs tried: {tried}, accepted: {}, panics: {}", accepted.len(), panicked.len());
    assert!(accepted.is_empty(), "accepted on rounds {accepted:?}");
    assert!(panicked.is_empty(), "panicked on rounds {panicked:?}");
}
