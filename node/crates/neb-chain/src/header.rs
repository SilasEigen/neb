//! Header rules of a child of the tip (spec/node.md section 6.1) and the target of a late block (section 6.2).
//!
//! The `bits` of a block is the target the schedule gives its round, and the shares of the round are measured on
//! it. The ticket of the block itself may meet a target that is easier by a power of two when the block is dated
//! long after the blocks before it, so a chain that most of its miners left does not wait for hours at the
//! difficulty they set. The work of such a block is that of the target its ticket had to meet.

use neb_block::{Header, Target, TargetError};
use neb_difficulty::{late_next_step, late_shift};

use crate::state::ChainState;

#[derive(Debug)]
/// Header rules 1 to 5 of spec/node.md section 6.1, in the order they are
/// checked.
pub enum HeaderError {
    Version,
    UnknownParent,
    Difficulty(String),
    BadBits,
    StaleTime,
    FutureTime,
}

impl std::fmt::Display for HeaderError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            HeaderError::Version => write!(f, "header version is not 1"),
            HeaderError::UnknownParent => write!(f, "parent is not the tip"),
            HeaderError::Difficulty(e) => write!(f, "difficulty: {e}"),
            HeaderError::BadBits => write!(f, "bits is not the value the chain computes"),
            HeaderError::StaleTime => write!(f, "time not after the median of the last 11"),
            HeaderError::FutureTime => write!(f, "time more than 120 s ahead"),
        }
    }
}

impl std::error::Error for HeaderError {}

/// Whether a block at `height` may be late, on a network whose late rule starts at `late_from`.
fn late_at(late_from: Option<u32>, height: u32) -> bool {
    late_from.is_some_and(|from| height >= from)
}

/// The newest time among `parent` and up to ten blocks before it: the eleven blocks of the median rule.
/// `header_of` gives the header of a block id; the walk stops at an id it does not know, as it does at the
/// genesis block.
pub fn newest_time(parent: &Header, header_of: impl Fn(&[u8; 32]) -> Option<Header>) -> u32 {
    let (mut newest, mut cur) = (parent.time, *parent);
    for _ in 0..10 {
        let Some(next) = header_of(&cur.parent) else { break };
        newest = newest.max(next.time);
        cur = next;
    }
    newest
}

/// How many times the target of the block `header` at `height` is doubled (spec/node.md section 6.2), for a caller
/// that holds blocks by id: 0 below `late_from`, otherwise `late_shift` from the newest of the eleven block times
/// before the block. 0 when `header_of` does not know the parent.
pub fn late_shift_of(
    late_from: Option<u32>,
    height: u32,
    header: &Header,
    header_of: impl Fn(&[u8; 32]) -> Option<Header>,
) -> u32 {
    if !late_at(late_from, height) {
        return 0;
    }
    header_of(&header.parent).map_or(0, |parent| late_shift(newest_time(&parent, &header_of), header.time))
}

/// The target the ticket of a block must meet: `min(target(bits) * 2^shift, 2^256 - 1)`, where `shift` is the
/// late shift of the block. The shift is at most that of the share target, so a late block is a share of its round.
pub fn proof_target(bits: u32, shift: u32) -> Result<Target, TargetError> {
    Ok(Target::from_bits(bits)?.shifted_left(shift).unwrap_or(Target([0xFF; 32])))
}

impl ChainState {
    /// Median of the times of the last 11 blocks (all of them when fewer
    /// exist): the element at index n / 2 of the sorted times. A child of the
    /// tip needs a later time (spec/node.md section 6.1).
    pub fn median_time(&self) -> u32 {
        let mut times: Vec<u32> = self.blocks.iter().rev().take(11).map(|b| b.header.time).collect();
        times.sort_unstable();
        times[times.len() / 2]
    }

    /// The newest time among the last 11 blocks (all of them when fewer exist): a child of the tip dated long
    /// after it is late (spec/node.md section 6.2).
    pub fn newest_time(&self) -> u32 {
        self.blocks.iter().rev().take(11).map(|b| b.header.time).max().expect("genesis is always present")
    }

    /// How many times the target of a child of the tip dated `time` is doubled (see [`late_shift_of`]).
    pub fn late_shift(&self, time: u32) -> u32 {
        if late_at(self.params.late_from, self.height() + 1) { late_shift(self.newest_time(), time) } else { 0 }
    }

    /// The first time after `time` at which a child of the tip gets a larger shift, `None` when no later time
    /// does: a job of the work service ends before it (spec/node.md section 7.1).
    pub fn late_next_step(&self, time: u32) -> Option<u32> {
        late_at(self.params.late_from, self.height() + 1).then(|| late_next_step(self.newest_time(), time)).flatten()
    }

    /// Header rules 1 to 5 of spec/node.md section 6.1 for a child of the
    /// tip, cheapest first: version, parent, `bits` from the difficulty rule,
    /// then the time window. `now` is the node's Unix time in seconds, a
    /// local input: it only bounds how far ahead a block may be, so nodes
    /// with different clocks can disagree on a block that is near the limit
    /// until the limit passes. The proof of work and the shares need the
    /// model and are checked by `verify_block`.
    pub fn check_header(&self, header: &Header, now: u32) -> Result<(), HeaderError> {
        if header.version != 1 {
            return Err(HeaderError::Version);
        }
        if header.parent != self.tip_id() {
            return Err(HeaderError::UnknownParent);
        }
        let want = self
            .params
            .difficulty
            .next_bits(self.height(), self.tip_time())
            .map_err(|e| HeaderError::Difficulty(e.to_string()))?;
        if header.bits != want {
            return Err(HeaderError::BadBits);
        }
        if header.time <= self.median_time() {
            return Err(HeaderError::StaleTime);
        }
        if u64::from(header.time) > u64::from(now) + 120 {
            return Err(HeaderError::FutureTime);
        }
        Ok(())
    }
}
