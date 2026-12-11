// Modified from experimental/ed25519-pokos of anza-xyz/cryptography (Apache-2.0):
// one SHA-512 segment over a bare 32-byte seed, no payload register.
//! Periodic columns and trace of the single seed segment.

use p3_field::PrimeCharacteristicRing;
use p3_koala_bear::KoalaBear;
use p3_matrix::dense::RowMajorMatrix;

use super::{
    AIR_WIDTH, INITIAL_STATE, K, MessageAirBundle, PERIODIC_BLOCK_START_SELECTOR, PERIODIC_FINAL_SELECTOR,
    PERIODIC_FIXED_INIT_W_SELECTOR, PERIODIC_K_BASE, PERIODIC_ROUND_SELECTOR, PERIODIC_SCHEDULE_SELECTOR,
    PERIODIC_W_BASE, PERIODIC_WIDTH, ROUNDS, SEGMENT_ROWS, Sha512Circuit, state_public_values, word_limbs,
    write_compression,
};
use crate::{FIXED_BLOCK_WORDS, SEED_WORDS, TRACE_ROWS, block_words, seed_block};

/// Row of the segment that holds the state after the last round.
const FINAL_ROW: usize = ROUNDS;

/// The periodic columns: round constants, the padding words of the block and the selectors.
pub(super) fn build_periodic_columns() -> Vec<Vec<KoalaBear>> {
    let mut columns = vec![vec![KoalaBear::ZERO; TRACE_ROWS]; PERIODIC_WIDTH];
    // The seed words are private and never read from here, so any seed will do.
    let block_words = block_words(seed_block(&[0; 32]));

    for row in 0..SEGMENT_ROWS {
        let mut set = |col: usize, value: KoalaBear| columns[col][row] = value;
        let is_fixed_w = (SEED_WORDS..FIXED_BLOCK_WORDS).contains(&row);

        if row < ROUNDS {
            for (limb, value) in word_limbs(K[row]).into_iter().enumerate() {
                set(PERIODIC_K_BASE + limb, value);
            }
        }
        if is_fixed_w {
            for (limb, value) in word_limbs(block_words[row]).into_iter().enumerate() {
                set(PERIODIC_W_BASE + limb, value);
            }
        }
        set(PERIODIC_BLOCK_START_SELECTOR, KoalaBear::from_bool(row == 0));
        set(PERIODIC_ROUND_SELECTOR, KoalaBear::from_bool(row < ROUNDS));
        set(PERIODIC_FIXED_INIT_W_SELECTOR, KoalaBear::from_bool(is_fixed_w));
        set(PERIODIC_SCHEDULE_SELECTOR, KoalaBear::from_bool((FIXED_BLOCK_WORDS..ROUNDS).contains(&(row + 1))));
        set(PERIODIC_FINAL_SELECTOR, KoalaBear::from_bool(row == FINAL_ROW));
    }

    columns
}

/// Lays the compression of `block` out as the trace, with its public values.
///
/// The rows after the segment stay zero: no selector is set there.
pub(super) fn build_seed_air_bundle(block: &[u8; 128]) -> MessageAirBundle {
    let mut main_values = vec![KoalaBear::ZERO; TRACE_ROWS * AIR_WIDTH];
    let rows = main_values.as_chunks_mut::<AIR_WIDTH>().0;
    let trace = Sha512Circuit::compress_block(&INITIAL_STATE, block);
    write_compression(&mut rows[..SEGMENT_ROWS], &trace);

    MessageAirBundle {
        main: RowMajorMatrix::new(main_values, AIR_WIDTH),
        final_public_values: state_public_values(trace.round_states[FINAL_ROW]),
    }
}

#[cfg(test)]
mod tests {
    use super::super::Sha512RoundAir;
    use super::*;

    #[test]
    fn periodic_columns_mark_the_roles() {
        let columns = build_periodic_columns();
        assert_eq!(columns.len(), PERIODIC_WIDTH);
        assert_eq!(columns[PERIODIC_FINAL_SELECTOR][FINAL_ROW], KoalaBear::ONE);
        assert_eq!(columns[PERIODIC_FINAL_SELECTOR][FINAL_ROW - 1], KoalaBear::ZERO);
        assert_eq!(columns[PERIODIC_BLOCK_START_SELECTOR][0], KoalaBear::ONE);
        // Word 4 of the block is the padding bit that follows a 32-byte message.
        assert_eq!(columns[PERIODIC_FIXED_INIT_W_SELECTOR][4], KoalaBear::ONE);
        assert_eq!(columns[PERIODIC_W_BASE + 3][4], KoalaBear::from_u32(0x8000));
        // Word 15 is the message length in bits.
        assert_eq!(columns[PERIODIC_W_BASE][15], KoalaBear::from_u32(256));
    }

    #[test]
    fn periodic_columns_leave_the_seed_rows_to_the_witness() {
        let columns = build_periodic_columns();
        let seed_rows_are_zero = |col: usize| columns[col][..SEED_WORDS].iter().all(|v| *v == KoalaBear::ZERO);
        assert!(seed_rows_are_zero(PERIODIC_SCHEDULE_SELECTOR));
        assert!(seed_rows_are_zero(PERIODIC_FIXED_INIT_W_SELECTOR));
        for limb in 0..4 {
            assert!(seed_rows_are_zero(PERIODIC_W_BASE + limb));
        }
    }

    #[test]
    fn periodic_columns_switch_off_the_padding_rows() {
        for column in &build_periodic_columns() {
            assert!(column[SEGMENT_ROWS..].iter().all(|v| *v == KoalaBear::ZERO));
        }
    }

    fn honest_bundle() -> MessageAirBundle {
        build_seed_air_bundle(&seed_block(&[7_u8; 32]))
    }

    fn satisfies_constraints(main: &RowMajorMatrix<KoalaBear>, public_values: &[KoalaBear]) -> bool {
        let air = Sha512RoundAir::seed();
        p3_air::check_all_constraints(&air, main, public_values, Some(1)).failures.is_empty()
    }

    #[test]
    fn honest_trace_satisfies_constraints() {
        let bundle = honest_bundle();
        assert!(satisfies_constraints(&bundle.main, &bundle.final_public_values));
    }

    #[test]
    fn every_cell_of_a_round_row_is_constrained() {
        let bundle = honest_bundle();
        // A seed row, the first padding row, a schedule row and the last round.
        for row in [1, SEED_WORDS, 20, K.len() - 1] {
            for col in 0..AIR_WIDTH {
                let mut main = bundle.main.clone();
                main.values[row * AIR_WIDTH + col] += KoalaBear::ONE;
                assert!(
                    !satisfies_constraints(&main, &bundle.final_public_values),
                    "column {col} is unconstrained on row {row}"
                );
            }
        }
    }

    #[test]
    fn every_public_value_is_bound() {
        let bundle = honest_bundle();
        for i in 0..bundle.final_public_values.len() {
            let mut public_values = bundle.final_public_values;
            public_values[i] += KoalaBear::ONE;
            assert!(!satisfies_constraints(&bundle.main, &public_values), "public value {i} is not bound");
        }
    }

    #[test]
    fn a_block_with_other_padding_is_rejected() {
        // A 33-byte message: the padding bit moves and the length changes.
        let mut longer = seed_block(&[7_u8; 32]);
        longer[32] = 7;
        longer[33] = 0x80;
        longer[127] = 8;
        longer[126] = 1;
        let bundle = build_seed_air_bundle(&longer);
        assert!(!satisfies_constraints(&bundle.main, &bundle.final_public_values));

        // The same seed followed by a wrong length word.
        let mut wrong_length = seed_block(&[7_u8; 32]);
        wrong_length[127] ^= 1;
        let bundle = build_seed_air_bundle(&wrong_length);
        assert!(!satisfies_constraints(&bundle.main, &bundle.final_public_values));
    }
}
