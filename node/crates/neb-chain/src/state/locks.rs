//! The table of lock states (spec/pq-locks.md section 5): which locks are closed to Ed25519, and the key that
//! spends each lock that changed its key. A block changes it after its transactions are checked, and a
//! disconnected block gives back the entries it replaced.

use std::collections::BTreeMap;

use neb_codec::Reader;

use super::{ChainParams, ChainState};
use crate::auth::{Lock, LockState};

/// What a block changed: each lock with the entry it had before, in the order of the changes.
pub(super) type LockUndo = Vec<(Lock, Option<LockState>)>;

#[derive(Default)]
pub(super) struct Locks(BTreeMap<Lock, LockState>);

fn put_entry(out: &mut Vec<u8>, lock: &Lock, state: Option<LockState>) {
    out.push(lock.0);
    out.extend_from_slice(&lock.1);
    match state {
        None => out.push(0),
        Some(LockState::Closed(height)) => {
            out.push(1);
            out.extend_from_slice(&height.to_le_bytes());
        }
        Some(LockState::Key(commit)) => {
            out.push(2);
            out.extend_from_slice(&commit);
        }
    }
}

fn entry(r: &mut Reader) -> Result<(Lock, Option<LockState>), String> {
    let lock_type = r.read_u8().map_err(|e| e.to_string())?;
    let lock_data: [u8; 32] = r.read_exact(32).map_err(|e| e.to_string())?.try_into().expect("32 bytes");
    let state = match r.read_u8().map_err(|e| e.to_string())? {
        0 => None,
        1 => Some(LockState::Closed(r.read_u32().map_err(|e| e.to_string())?)),
        2 => Some(LockState::Key(r.read_exact(32).map_err(|e| e.to_string())?.try_into().expect("32 bytes"))),
        _ => return Err("a lock state is not one of the three".into()),
    };
    Ok(((lock_type, lock_data), state))
}

/// A count of entries, refused when the bytes left cannot hold that many: an entry is 34 bytes or more.
fn count(r: &mut Reader) -> Result<usize, String> {
    let n = r.read_u32().map_err(|e| e.to_string())? as usize;
    if n.saturating_mul(34) > r.remaining() {
        return Err("a count is larger than the file".into());
    }
    Ok(n)
}

impl Locks {
    pub(super) fn get(&self, lock: &Lock) -> Option<LockState> {
        self.0.get(lock).copied()
    }

    /// Applies the changes of a block in their order, the last change of a lock standing, and returns what
    /// `undo` needs.
    pub(super) fn apply(&mut self, changes: Vec<(Lock, LockState)>) -> LockUndo {
        changes.into_iter().map(|(lock, state)| (lock, self.0.insert(lock, state))).collect()
    }

    /// The inverse of `apply`.
    pub(super) fn undo(&mut self, undo: LockUndo) {
        for (lock, before) in undo.into_iter().rev() {
            match before {
                Some(state) => self.0.insert(lock, state),
                None => self.0.remove(&lock),
            };
        }
    }

    /// The table and the undo records of the kept blocks, as the last section of a state file. Nothing is written
    /// while no lock ever changed: the file is then the one of a node without this table.
    pub(super) fn put<'a>(&self, undos: impl Iterator<Item = &'a LockUndo> + Clone, out: &mut Vec<u8>) {
        if self.0.is_empty() && undos.clone().all(|u| u.is_empty()) {
            return;
        }
        out.extend_from_slice(&(self.0.len() as u32).to_le_bytes());
        for (lock, state) in &self.0 {
            put_entry(out, lock, Some(*state));
        }
        for undo in undos {
            out.extend_from_slice(&(undo.len() as u32).to_le_bytes());
            for (lock, before) in undo {
                put_entry(out, lock, *before);
            }
        }
    }

    /// Reads what `put` wrote for `undos` kept blocks; an input that ends here is an empty table.
    pub(super) fn read(r: &mut Reader, undos: usize) -> Result<(Locks, Vec<LockUndo>), String> {
        if r.remaining() == 0 {
            return Ok((Locks::default(), vec![Vec::new(); undos]));
        }
        let mut table = BTreeMap::new();
        for _ in 0..count(r)? {
            let (lock, state) = entry(r)?;
            let state = state.ok_or("the table lists a lock without a state")?;
            if table.insert(lock, state).is_some() {
                return Err("a lock is listed twice".into());
            }
        }
        let mut records = Vec::with_capacity(undos);
        for _ in 0..undos {
            let mut record = Vec::new();
            for _ in 0..count(r)? {
                record.push(entry(r)?);
            }
            records.push(record);
        }
        Ok((Locks(table), records))
    }
}

impl ChainParams {
    /// Whether the rules of spec/pq-locks.md hold for a block at `height`: from `pq_from` on.
    pub fn pq_at(&self, height: u32) -> bool {
        self.pq_from.is_some_and(|from| height >= from)
    }
}

impl ChainState {
    /// The entry of `lock` in the table of the tip; `None` for a lock that never changed.
    pub fn lock_state(&self, lock: &Lock) -> Option<LockState> {
        self.locks.get(lock)
    }

    /// Whether the rules of spec/pq-locks.md hold for the next block.
    pub fn pq_next(&self) -> bool {
        self.params.pq_at(self.height() + 1)
    }
}
