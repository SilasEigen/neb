//! Tests of the late rule (spec/node.md section 6.2) on blocks mined on the easy parameters of `demo`: a block
//! dated long after the blocks before it meets an easier target, from the height of the rule on and not before,
//! the shares of its round are still measured on its `bits`, and its work is that of the eased target.

use std::collections::BTreeMap;

use neb_block::{Header, Target};
use neb_difficulty::{LATE_AFTER, LATE_MAX_SHIFT, LATE_STEP};
use neb_pow::shares::ShareBuffers;

use crate::block::{Block, ShareRecord};
use crate::demo;
use crate::header::{late_shift_of, newest_time, proof_target};
use crate::model::{ProofError, SHARE_RATIO_LOG2, attempt_ticket, share_key, share_target};
use crate::state::{ChainError, ChainParams, ChainState, project_share, subsidy};
use crate::work::Work;

const T0: u32 = 1_800_000_000;
/// The height the rule starts at in these tests.
const FROM: u32 = 3;

fn params(from: Option<u32>) -> ChainParams {
    let mut p = demo::easy_params(T0, demo::PROJECT_LOCK);
    p.late_from = from;
    p
}

/// A chain of `height` blocks 60 s apart; also returns the round of its tip, for the next block to list.
fn chain(from: Option<u32>, height: u32) -> (ChainState, Vec<ShareRecord>) {
    let mut state = ChainState::from_genesis(params(from), demo::easy_genesis(T0)).expect("genesis");
    let mut round = Vec::new();
    for _ in 0..height {
        let (block, next) = demo::mine_plain(&state, round);
        state.connect_block(&block).expect("a mined block connects");
        round = next;
    }
    (state, round)
}

/// A child of the tip dated `time` that lists `shares`, with the first nonce whose ticket is above `above` and at
/// most `at_most`, and the records of its round up to that nonce.
fn child(
    state: &ChainState,
    time: u32,
    shares: Vec<ShareRecord>,
    above: Option<&Target>,
    at_most: &Target,
) -> (Block, Vec<ShareRecord>) {
    let height = state.height() + 1;
    let reward = subsidy(height);
    let mut coinbase = demo::coinbase(height, demo::MINER_LOCK, demo::PROJECT_LOCK, reward - project_share(reward));
    coinbase.inputs[0].witness = state.params.coinbase_witness(height, &state.tip_models(), &[0u8; 8]);
    let bits = state.params.difficulty.next_bits(state.height(), state.tip_time()).expect("difficulty");
    let mut block = demo::block_with_shares(state.tip_id(), time, bits, 0, vec![coinbase], shares);
    let round_target = share_target(bits).expect("bits");
    let (models, mut buffers, mut round) = (state.tip_models(), ShareBuffers::new(), Vec::new());
    for nonce in 0.. {
        let record = ShareRecord { body_root: block.header.body_root, time, nonce };
        let ticket = attempt_ticket(
            &state.params,
            &mut buffers,
            height,
            &models,
            &share_key(&record, block.header.parent, bits),
        );
        if round_target.admits(&ticket) {
            round.push(record);
        }
        if at_most.admits(&ticket) && above.is_none_or(|t| !t.admits(&ticket)) {
            block.header.nonce = nonce;
            break;
        }
    }
    round.sort_unstable();
    (block, round)
}

fn bad_pow<T>(r: Result<T, ChainError>) -> bool {
    matches!(r, Err(ChainError::Proof(ProofError::BadPow)))
}

#[test]
fn a_late_block_meets_the_eased_target_and_only_a_late_one() {
    let (mut state, round) = chain(Some(FROM), FROM);
    let newest = state.newest_time();
    assert_eq!((newest, state.height()), (T0 + 60 * FROM, FROM));
    let bits = state.params.difficulty.next_bits(state.height(), state.tip_time()).unwrap();
    let (base, eased) = (Target::from_bits(bits).unwrap(), proof_target(bits, 1).unwrap());
    assert_eq!(base.shifted_left(1), Some(eased));

    // One second before the limit the ticket must meet the target of `bits`.
    let (early, _) = child(&state, newest + LATE_AFTER - 1, round.clone(), Some(&base), &eased);
    assert_eq!(state.late_shift(early.header.time), 0);
    assert!(bad_pow(state.verify_block(&early)));

    // At the limit a ticket between the two targets is enough, and the block keeps the `bits` of the schedule.
    let (late, late_round) = child(&state, newest + LATE_AFTER, round.clone(), Some(&base), &eased);
    assert_eq!((state.late_shift(late.header.time), late.header.bits), (1, bits));
    assert!(state.check_header(&late.header, late.header.time).is_ok());

    // A node without the rule, and a node whose rule starts above this height, refuse that block.
    for from in [None, Some(FROM + 2)] {
        let (other, _) = chain(from, FROM);
        assert_eq!((other.tip_id(), other.late_shift(late.header.time)), (state.tip_id(), 0));
        assert!(bad_pow(other.verify_block(&late)));
    }

    // The round of the late block was measured on its `bits`: the next block lists it.
    state.connect_block(&late).expect("the late block connects");
    assert!(!late_round.is_empty());
    let (next, _) = demo::mine_plain(&state, late_round);
    state.connect_block(&next).expect("the block after a late block lists its round");
}

#[test]
fn the_shift_grows_with_the_delay_up_to_the_share_target() {
    let (state, round) = chain(Some(1), 2);
    let newest = state.newest_time();
    let bits = state.params.difficulty.next_bits(state.height(), state.tip_time()).unwrap();
    for shift in 1..=LATE_MAX_SHIFT {
        let time = newest + LATE_AFTER + (shift - 1) * LATE_STEP;
        assert_eq!((state.late_shift(time - 1), state.late_shift(time)), (shift - 1, shift));
        // A ticket above the target of the shift before is accepted at this time and refused one second earlier.
        let (lower, upper) = (proof_target(bits, shift - 1).unwrap(), proof_target(bits, shift).unwrap());
        let (mut block, _) = child(&state, time, round.clone(), Some(&lower), &upper);
        assert!(state.verify_block(&block).is_ok(), "shift {shift}");
        (block, _) = child(&state, time - 1, round.clone(), Some(&lower), &upper);
        assert!(bad_pow(state.verify_block(&block)), "shift {shift}");
    }
    // The largest shift is that of the share target, and it holds however late the block is.
    assert_eq!(LATE_MAX_SHIFT, SHARE_RATIO_LOG2);
    assert_eq!(proof_target(bits, LATE_MAX_SHIFT).unwrap(), share_target(bits).unwrap());
    assert_eq!(state.late_shift(newest + 86_400), LATE_MAX_SHIFT);
}

#[test]
fn the_delay_counts_from_the_newest_of_the_eleven_times() {
    // Times that go back and forth, as the median rule allows: the walk over a block map and the state agree, and
    // a low time on the tip does not bring the limit closer.
    let mut state = ChainState::from_genesis(params(Some(1)), demo::easy_genesis(T0)).expect("genesis");
    state.verify_pow = false;
    let mut blocks: BTreeMap<[u8; 32], Block> = BTreeMap::from([(state.tip_id(), state.tip().clone())]);
    let offsets = [60u32, 400, 70, 80, 500, 90, 100, 110, 120, 130, 140, 150, 160, 170, 180, 190, 200];
    for (i, offset) in offsets.iter().enumerate() {
        let (block, _) = child(&state, T0 + offset, Vec::new(), None, &Target([0xFF; 32]));
        state.connect_block(&block).expect("connects");
        blocks.insert(block.id(), block);
        let newest = T0 + offsets[i.saturating_sub(10)..=i].iter().max().unwrap();
        assert_eq!(state.newest_time(), newest, "after block {}", i + 1);
        let header_of = |id: &[u8; 32]| blocks.get(id).map(|b| b.header);
        assert_eq!(newest_time(&state.tip().header, header_of), newest);
        for time in [newest + LATE_AFTER - 1, newest + LATE_AFTER, newest + LATE_AFTER + LATE_STEP, T0] {
            let header = Header { time, ..child_header(&state) };
            assert_eq!(late_shift_of(Some(1), state.height() + 1, &header, header_of), state.late_shift(time));
        }
    }
    // The time 500 left the window of eleven: the newest is now 200, not the tip of the walk alone.
    assert_eq!((state.tip_time(), state.newest_time()), (T0 + 200, T0 + 200));
    // A caller that does not hold the parent, or a height below the rule, gives no shift.
    let header = Header { time: u32::MAX, ..child_header(&state) };
    assert_eq!(late_shift_of(Some(1), state.height() + 1, &header, |_| None), 0);
    let header_of = |id: &[u8; 32]| blocks.get(id).map(|b| b.header);
    assert_eq!(late_shift_of(Some(state.height() + 2), state.height() + 1, &header, header_of), 0);
    assert_eq!(late_shift_of(None, state.height() + 1, &header, header_of), 0);
    assert_eq!(late_shift_of(Some(state.height() + 1), state.height() + 1, &header, header_of), LATE_MAX_SHIFT);
}

fn child_header(state: &ChainState) -> Header {
    Header { version: 1, parent: state.tip_id(), body_root: [0; 32], time: 0, bits: demo::EASY_BITS, nonce: 0 }
}

#[test]
fn the_work_of_a_block_is_that_of_the_target_it_met() {
    for bits in [demo::EASY_BITS, 0xC280_0000, 0x0080_0000, 0xC1FE_8780] {
        let target = Target::from_bits(bits).unwrap();
        assert_eq!(Work::of_target(&target), Work::of_bits(bits).unwrap());
        // Each doubling of the target halves the work, to the rounding of the division.
        let mut before = Work::of_bits(bits).unwrap();
        for shift in 1..=LATE_MAX_SHIFT {
            let work = Work::of_target(&proof_target(bits, shift).unwrap());
            assert!(work < before && before <= work + work + Work([2, 0, 0, 0]), "bits {bits:#x} shift {shift}");
            before = work;
        }
    }
    // A target that would pass 2^256 stops at the largest one, whose work is one attempt.
    assert_eq!(proof_target(demo::EASY_LIMIT_BITS, 1).unwrap(), Target([0xFF; 32]));
    assert_eq!(Work::of_target(&Target([0xFF; 32])), Work([1, 0, 0, 0]));
}
