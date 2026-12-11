//! Looks for trace cells that no constraint binds.
//!
//! Each cell of the trace is changed alone, a bit flipped or a limb raised by one, and the
//! constraints are checked again.  A change that still passes marks a cell the prover may
//! choose freely; the test lists the cells where that is expected and why it is harmless.

use p3_field::PrimeCharacteristicRing;
use p3_koala_bear::KoalaBear;

use super::*;
use crate::{TRACE_ROWS, seed_block};

fn is_bit_column(col: usize) -> bool {
    (BIT_A_BASE..LIMB_BASE).contains(&col) || (CARRY_BIT_BASE..AIR_WIDTH).contains(&col)
}

/// The `(row, column)` of every cell whose change alone leaves all constraints satisfied.
fn unbound_cells(seed: [u8; 32]) -> Vec<(usize, usize)> {
    let bundle = Sha512Circuit::build_seed_air_bundle(&seed_block(&seed));
    let air = Sha512RoundAir::seed();
    let mut main = bundle.main;
    let mut unbound = Vec::new();
    for row in 0..TRACE_ROWS {
        for col in 0..AIR_WIDTH {
            let cell = row * AIR_WIDTH + col;
            let honest = main.values[cell];
            main.values[cell] = if is_bit_column(col) { KoalaBear::ONE - honest } else { honest + KoalaBear::ONE };
            let passes =
                p3_air::check_all_constraints(&air, &main, &bundle.final_public_values, Some(1)).failures.is_empty();
            if passes {
                unbound.push((row, col));
            }
            main.values[cell] = honest;
        }
    }
    unbound
}

/// The cells that are free by design.
fn cells_nothing_reads() -> Vec<(usize, usize)> {
    let mut cells = Vec::new();
    // Row 0: the last pipeline stage is only read from row 15 on, and no earlier row
    // writes it.
    for limb in 0..LIMBS_PER_WORD {
        cells.push((0, sched_col(SCHED_STAGES - 1, limb)));
    }
    // Row 80 runs no round: its message word and its round carries feed nothing.
    for col in (BIT_W_BASE..LIMB_BASE).chain(CARRY_A_BIT_BASE..CARRY_SCHED_BIT_BASE) {
        cells.push((ROUNDS, col));
    }
    // Padding rows: no selector is set.  Only the schedule carries are pinned to zero.
    for row in SEGMENT_ROWS..TRACE_ROWS {
        for col in 0..CARRY_SCHED_BIT_BASE {
            cells.push((row, col));
        }
    }
    cells.sort_unstable();
    cells
}

#[test]
#[ignore = "checks every cell of the trace, about a minute; run with --ignored"]
fn the_only_unbound_cells_are_the_ones_nothing_reads() {
    let counting: [u8; 32] = core::array::from_fn(|i| (i * 37 + 11) as u8);
    for seed in [[7_u8; 32], counting] {
        let unbound = unbound_cells(seed);
        let expected = cells_nothing_reads();
        let surprising: Vec<_> = unbound.iter().filter(|c| !expected.contains(c)).collect();
        let missing: Vec<_> = expected.iter().filter(|c| !unbound.contains(c)).collect();
        println!(
            "cells checked: {}, unbound: {}, expected unbound: {}",
            TRACE_ROWS * AIR_WIDTH,
            unbound.len(),
            expected.len()
        );
        assert!(surprising.is_empty(), "unbound cells: {surprising:?}");
        assert!(missing.is_empty(), "bound cells expected free: {missing:?}");
    }
}
