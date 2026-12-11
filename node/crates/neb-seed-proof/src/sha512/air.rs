// Modified from experimental/ed25519-pokos of anza-xyz/cryptography (Apache-2.0):
// one SHA-512 segment over a bare 32-byte seed, no payload register.
//! Plonky3 AIR definition for the SHA-512 compression circuit.
//!
//! This module stitches together the column layout ([`columns`]), constraint logic
//! ([`constraints`]), and trace-building utilities ([`trace_builder`]) into a single
//! [`Sha512RoundAir`] that Plonky3 can prove and verify.
//!
//! ## Trace layout (`SEGMENT_ROWS` rows per segment × `AIR_WIDTH` columns)
//!
//! | Row of a segment | Role |
//! |------------------|------|
//! | 0 – 79           | One SHA-512 compression round per row |
//! | 80               | Post-round-80 working state (before feed-forward); public values are bound here |
//!
//! There is one segment; the rest of the power-of-two trace is padding, where no selector
//! is set and nothing is computed.
//!
//! ## Soundness of the additions
//!
//! Words are added limb by limb with explicit carries.  Each such constraint has the form
//! `out + 2¹⁶·carry = terms + carry_in` over the field.  Every term and `out` is a 16-bit
//! value — a limb packed from bit columns, a limb copied from one, or a public constant —
//! and the carry is packed from bit columns wide enough for the largest possible sum.  Both
//! sides therefore stay far below the field modulus, the equation holds over the integers,
//! and `out` and `carry` are the unique quotient and remainder of the sum by 2¹⁶.
//!
//! ## Public values
//!
//! The statement exposes [`PUBLIC_VALUE_COUNT`] public values: the first four
//! pre-feed-forward words of the final state, each as four 16-bit limbs.  The other four
//! words stay private.  A whole 64-bit word does not fit in a field element, so binding
//! the limbs is what pins every bit of the public half.  The verifier reconstructs the
//! first 32 bytes of the SHA-512 digest externally by adding the standard initial state
//! word-wise modulo 2⁶⁴, so the AIR does **not** constrain the feed-forward addition.
//!
//! ## Periodic columns
//!
//! Everything public that varies by row is a periodic column rather than a committed
//! trace, so it costs nothing in the proof: the prover and the verifier each evaluate it
//! from the AIR.  The periodic columns carry:
//! * The round constant K[i] for each round row.
//! * W[4..15], the padding of a 32-byte message; the four seed words W[0..3] are private.
//! * Selector columns controlling which constraint groups are active.
//!
//! Their period is the whole trace.  The initial working state enters the constraints as
//! plain constants.
//!
//! The trace assembly is split into `air/seed_chain.rs` so this file can stay focused on
//! the SHA-512 round AIR and base trace layout.

#[cfg(test)]
#[path = "air/attack_tests.rs"]
mod attack_tests;
#[path = "air/columns.rs"]
mod columns;
#[path = "air/constraints.rs"]
mod constraints;
#[path = "air/seed_chain.rs"]
mod seed_chain;
#[path = "air/trace_builder.rs"]
mod trace_builder;

use std::borrow::Cow;

use p3_air::{Air, AirBuilder, BaseAir, WindowAccess};
use p3_field::PrimeCharacteristicRing;
use p3_koala_bear::KoalaBear;
use p3_matrix::dense::RowMajorMatrix;

use super::circuit::Sha512Circuit;
use super::constants::{INITIAL_STATE, K};
use super::ops::{ch, maj};
use columns::*;
use constraints::*;
use trace_builder::*;

/// Limbs of the public output: the first four words of the pre-feed-forward SHA-512
/// state, which become the first 32 bytes of the digest.
pub(crate) const PUBLIC_VALUE_COUNT: usize = 4 * LIMBS_PER_WORD;

/// The public values that bind the first four words of a pre-feed-forward SHA-512 state.
pub(crate) fn state_public_values(state: [u64; 8]) -> [KoalaBear; PUBLIC_VALUE_COUNT] {
    let mut values = [KoalaBear::ZERO; PUBLIC_VALUE_COUNT];
    for (limbs, word) in values.as_chunks_mut::<LIMBS_PER_WORD>().0.iter_mut().zip(state) {
        *limbs = word_limbs(word);
    }
    values
}

/// The Plonky3 AIR for one SHA-512 compression of a padded 32-byte seed.
///
/// `Sha512RoundAir` implements the [`Air`] trait and holds the periodic columns: the 80
/// round constants, the fixed block words, and selector metadata.  All of
/// it is public and fixed by the protocol, so the prover and the verifier build the same
/// AIR without exchanging anything.
#[derive(Clone, Debug)]
pub struct Sha512RoundAir {
    periodic: Vec<Vec<KoalaBear>>,
}

impl Sha512RoundAir {
    /// The AIR that proves the seed hash.
    pub(crate) fn seed() -> Self {
        Self { periodic: seed_chain::build_periodic_columns() }
    }
}

impl BaseAir<KoalaBear> for Sha512RoundAir {
    fn width(&self) -> usize {
        AIR_WIDTH
    }

    fn num_periodic_columns(&self) -> usize {
        PERIODIC_WIDTH
    }

    fn periodic_columns(&self) -> Cow<'_, [Vec<KoalaBear>]> {
        Cow::Borrowed(&self.periodic)
    }

    fn num_public_values(&self) -> usize {
        PUBLIC_VALUE_COUNT
    }
}

impl<AB> Air<AB> for Sha512RoundAir
where
    AB: AirBuilder<F = KoalaBear>,
{
    fn eval(&self, builder: &mut AB) {
        let main = builder.main();
        let periodic: [AB::Expr; PERIODIC_WIDTH] = core::array::from_fn(|i| builder.periodic_values()[i].into());
        let sel = |col: usize| periodic[col].clone();
        let local = main.current_slice();
        let next = main.next_slice();
        let two16 = limb_modulus();

        // Every bit column holds a bit, on every row.
        for &bit in local[BIT_A_BASE..LIMB_BASE].iter().chain(&local[CARRY_BIT_BASE..AIR_WIDTH]) {
            builder.assert_bool(bit);
        }

        // A segment starts from the SHA-512 initial state.
        let mut block_start = builder.when(sel(PERIODIC_BLOCK_START_SELECTOR));
        let [a, b, c, _, e, f, g, _] = INITIAL_STATE;
        for limb in 0..LIMBS_PER_WORD {
            for (word, initial) in INITIAL_STATE.into_iter().enumerate() {
                block_start.assert_eq(state_limb::<AB>(local, word, limb), word_limbs(initial)[limb]);
            }
            block_start.assert_eq(local[limb_col(LIMB_MAJ, limb)], word_limbs(maj(a, b, c))[limb]);
            block_start.assert_eq(local[limb_col(LIMB_CH, limb)], word_limbs(ch(e, f, g))[limb]);
        }

        // The first four words of the final state are public.
        let public: [AB::PublicVar; PUBLIC_VALUE_COUNT] = core::array::from_fn(|i| builder.public_values()[i]);
        let mut final_row = builder.when(sel(PERIODIC_FINAL_SELECTOR));
        for (i, &value) in public.iter().enumerate() {
            let (word, limb) = (i / LIMBS_PER_WORD, i % LIMBS_PER_WORD);
            final_row.assert_eq(value, state_limb::<AB>(local, word, limb));
        }

        // Of the first 16 message words, the four seed words are private witness bits and
        // the other twelve are the public padding of a 32-byte message.
        for limb in 0..LIMBS_PER_WORD {
            builder
                .when(sel(PERIODIC_FIXED_INIT_W_SELECTOR))
                .assert_eq(limb_from_bits::<AB>(local, BIT_W_BASE, limb), sel(PERIODIC_W_BASE + limb));
        }

        // One round: the next row holds the state after this row's round.
        let mut round = builder.when(sel(PERIODIC_ROUND_SELECTOR));
        let mut carry_in_a = AB::Expr::ZERO;
        let mut carry_in_e = AB::Expr::ZERO;
        for limb in 0..LIMBS_PER_WORD {
            let word_limb = limb_from_bits::<AB>(local, BIT_W_BASE, limb);
            // T1 = h + Σ1(e) + Ch(e, f, g) + K[i] + W[i], unreduced.
            let t1 = local[limb_col(LIMB_H, limb)]
                + sigma_limb::<AB>(local, BIT_E_BASE, BIG_SIGMA1, limb)
                + local[limb_col(LIMB_CH, limb)]
                + sel(PERIODIC_K_BASE + limb)
                + word_limb.clone();

            // e' = d + T1 and a' = T1 + Σ0(a) + Maj(a, b, c), both modulo 2⁶⁴.
            let carry_e = carry::<AB>(local, CARRY_E_BIT_BASE, ROUND_CARRY_BITS, limb);
            round.assert_eq(
                limb_from_bits::<AB>(next, BIT_E_BASE, limb) + carry_e.clone() * two16,
                local[limb_col(LIMB_D, limb)] + t1.clone() + carry_in_e,
            );
            carry_in_e = carry_e;

            let carry_a = carry::<AB>(local, CARRY_A_BIT_BASE, ROUND_CARRY_BITS, limb);
            round.assert_eq(
                limb_from_bits::<AB>(next, BIT_A_BASE, limb) + carry_a.clone() * two16,
                t1 + sigma_limb::<AB>(local, BIT_A_BASE, BIG_SIGMA0, limb)
                    + local[limb_col(LIMB_MAJ, limb)]
                    + carry_in_a,
            );
            carry_in_a = carry_a;

            // The other working variables shift: c' = b, d' = c, g' = f, h' = g.
            round.assert_eq(next[limb_col(LIMB_C, limb)], limb_from_bits::<AB>(local, BIT_B_BASE, limb));
            round.assert_eq(next[limb_col(LIMB_D, limb)], local[limb_col(LIMB_C, limb)]);
            round.assert_eq(next[limb_col(LIMB_G, limb)], limb_from_bits::<AB>(local, BIT_F_BASE, limb));
            round.assert_eq(next[limb_col(LIMB_H, limb)], local[limb_col(LIMB_G, limb)]);

            // The next row's Maj and Ch read its (a, b, c) = (a', a, b) and (e, f, g) =
            // (e', e, f), all of which this window holds as bits.
            round.assert_eq(
                next[limb_col(LIMB_MAJ, limb)],
                maj_limb::<AB>([(next, BIT_A_BASE), (local, BIT_A_BASE), (local, BIT_B_BASE)], limb),
            );
            round.assert_eq(
                next[limb_col(LIMB_CH, limb)],
                ch_limb::<AB>([(next, BIT_E_BASE), (local, BIT_E_BASE), (local, BIT_F_BASE)], limb),
            );

            // The schedule pipeline moves one stage, taking in this row's W where due.
            round.assert_eq(next[sched_col(0, limb)], word_limb.clone());
            for stage in 1..SCHED_STAGES {
                let carried: AB::Expr = local[sched_col(stage - 1, limb)].into();
                let taken_in = match stage {
                    SCHED_STAGE_SMALL_SIGMA0 => sigma_limb::<AB>(local, BIT_W_BASE, SMALL_SIGMA0, limb),
                    SCHED_STAGE_WORD => word_limb.clone(),
                    SCHED_STAGE_SMALL_SIGMA1 => sigma_limb::<AB>(local, BIT_W_BASE, SMALL_SIGMA1, limb),
                    _ => AB::Expr::ZERO,
                };
                round.assert_eq(next[sched_col(stage, limb)], carried + taken_in);
            }
        }
        // b' = a and f' = e, bit by bit.
        for bit in 0..WORD_BITS {
            round.assert_eq(next[BIT_B_BASE + bit], local[BIT_A_BASE + bit]);
            round.assert_eq(next[BIT_F_BASE + bit], local[BIT_E_BASE + bit]);
        }

        // Past the block words, the next row's W is the last pipeline stage modulo 2⁶⁴.
        let mut carry_in = AB::Expr::ZERO;
        for limb in 0..LIMBS_PER_WORD {
            let carry_out = carry::<AB>(local, CARRY_SCHED_BIT_BASE, SCHED_CARRY_BITS, limb);
            builder.when(sel(PERIODIC_SCHEDULE_SELECTOR)).assert_eq(
                limb_from_bits::<AB>(next, BIT_W_BASE, limb) + carry_out.clone() * two16,
                local[sched_col(SCHED_STAGES - 1, limb)] + carry_in,
            );
            carry_in = carry_out;
        }
        // Elsewhere the schedule carries have nothing to carry.
        for &bit in &local[CARRY_SCHED_BIT_BASE..AIR_WIDTH] {
            builder.when(AB::Expr::ONE - sel(PERIODIC_SCHEDULE_SELECTOR)).assert_zero(bit);
        }
    }
}

impl Sha512Circuit {
    pub(crate) fn build_seed_air_bundle(block: &[u8; 128]) -> MessageAirBundle {
        seed_chain::build_seed_air_bundle(block)
    }
}

pub(crate) struct MessageAirBundle {
    pub(crate) main: RowMajorMatrix<KoalaBear>,
    pub(crate) final_public_values: [KoalaBear; PUBLIC_VALUE_COUNT],
}

pub(crate) use columns::{AIR_WIDTH, SEGMENT_ROWS};
