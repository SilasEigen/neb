//! The witness forms of spec/pq-locks.md section 6: how the inputs of a lock of type 1 or 3 are authorized from
//! `pq_from` on, and what each form does to the state of its lock.
//!
//! Two checks, because they do not cost the same and do not depend on the same things. `check_forms` compares the
//! forms with the lock states: a few hashes, to run again whenever a state may have changed. `check_proofs`
//! verifies the signatures and the proofs, which no lock state changes. A transaction is valid when both pass.

use ed25519_dalek::{Signature, Verifier, VerifyingKey};
use neb_seed_proof::neb::lock_of_key_half;

use crate::keys;
use crate::tx::{LOCK_KEYED, LOCK_SINGLE, Transaction, TxOut, h};

/// Blocks between the close of a lock and the attach of a key (spec/pq-locks.md section 6.2): more than a
/// reorganisation removes.
pub const ATTACH_DELAY: u32 = 100;

pub const FORM_CLOSE: u8 = 1;
pub const FORM_ATTACH: u8 = 2;
pub const FORM_SPEND: u8 = 3;
pub const FORM_ROTATE: u8 = 4;

/// A lock: its type and its data.
pub type Lock = (u8, [u8; 32]);

/// The entry of a lock in the table of spec/pq-locks.md section 5.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LockState {
    /// Closed to Ed25519 by the block of this height; no key yet.
    Closed(u32),
    /// The commitment of the key that spends the lock.
    Key([u8; 32]),
}

/// A witness of one of the four forms, borrowed from the transaction.
#[derive(Clone, Copy)]
enum Form<'a> {
    Close { key: &'a [u8], sig: &'a [u8] },
    Attach { half: &'a [u8], commit: &'a [u8], proof: &'a [u8] },
    Spend { alg: u8, key: &'a [u8], sig: &'a [u8] },
    Rotate { alg: u8, key: &'a [u8], commit: &'a [u8], sig: &'a [u8] },
}

impl<'a> Form<'a> {
    /// Splits a witness into the fields of its form. The fields of fixed length have that length; a signature or
    /// a proof is what is left, and its verification judges its length.
    fn parse(w: &'a [u8]) -> Result<Form<'a>, &'static str> {
        let (&form, rest) = w.split_first().ok_or("empty witness")?;
        let short = "witness too short for its form";
        match form {
            FORM_CLOSE if rest.len() == 96 => Ok(Form::Close { key: &rest[..32], sig: &rest[32..] }),
            FORM_CLOSE => Err("a close is a public key and a signature"),
            FORM_ATTACH => {
                let (fixed, proof) = rest.split_at_checked(64).ok_or(short)?;
                Ok(Form::Attach { half: &fixed[..32], commit: &fixed[32..], proof })
            }
            FORM_SPEND | FORM_ROTATE => {
                let (&alg, rest) = rest.split_first().ok_or(short)?;
                let len = keys::public_key_len(alg).ok_or("unknown signature algorithm")?;
                let (key, rest) = rest.split_at_checked(len).ok_or(short)?;
                if form == FORM_SPEND {
                    return Ok(Form::Spend { alg, key, sig: rest });
                }
                let (commit, sig) = rest.split_at_checked(32).ok_or(short)?;
                Ok(Form::Rotate { alg, key, commit, sig })
            }
            _ => Err("unknown witness form"),
        }
    }

    fn byte(&self) -> u8 {
        match self {
            Form::Close { .. } => FORM_CLOSE,
            Form::Attach { .. } => FORM_ATTACH,
            Form::Spend { .. } => FORM_SPEND,
            Form::Rotate { .. } => FORM_ROTATE,
        }
    }

    /// The commitment the form carries, which the message covers.
    fn extra(&self) -> &'a [u8] {
        match self {
            Form::Close { .. } | Form::Spend { .. } => &[],
            Form::Attach { commit, .. } | Form::Rotate { commit, .. } => commit,
        }
    }
}

/// How one input is authorized.
enum Role<'a> {
    /// By its own witness, as before `pq_from`: a 96-byte signature or a multisig witness.
    Own,
    /// By the form of its witness, which also covers the later inputs of the same lock.
    First(Form<'a>),
    /// By the form of an earlier input of the same lock; its own witness is empty.
    Covered,
}

fn key32(bytes: &[u8]) -> [u8; 32] {
    bytes.try_into().expect("a field of 32 bytes")
}

/// `auth` of spec/pq-locks.md section 5.
pub fn auth_message(
    chain_id: &[u8; 32],
    txid: &[u8; 32],
    form: u8,
    lock: &Lock,
    total: u128,
    extra: &[u8],
) -> [u8; 32] {
    h(b"auth", &[chain_id, txid, &[form], &[lock.0], &lock.1, &total.to_le_bytes(), extra])
}

impl Transaction {
    /// The role of each input, `spent[i]` being the output that input `i` spends. With `pq` false every input
    /// has its own witness, as before `pq_from`.
    fn roles(&self, spent: &[TxOut], pq: bool) -> Result<Vec<Role<'_>>, (usize, String)> {
        let mut roles: Vec<Role> = Vec::with_capacity(spent.len());
        for (i, out) in spent.iter().enumerate() {
            let witness = &self.inputs[i].witness;
            let keyed = out.lock_type == LOCK_SINGLE || out.lock_type == LOCK_KEYED;
            let first = (0..i).find(|&j| spent[j].lock_type == out.lock_type && spent[j].lock_data == out.lock_data);
            let role = match first {
                _ if !pq || !keyed => Role::Own,
                Some(j) if matches!(roles[j], Role::Own) => Role::Own,
                Some(_) if witness.is_empty() => Role::Covered,
                Some(_) => return Err((i, "an earlier input authorizes this lock: the witness must be empty".into())),
                None if out.lock_type == LOCK_SINGLE && witness.len() == 96 => Role::Own,
                None => Role::First(Form::parse(witness).map_err(|why| (i, why.to_string()))?),
            };
            roles.push(role);
        }
        Ok(roles)
    }

    /// The message that the form of the first input of `lock` signs.
    fn auth_of(&self, chain_id: &[u8; 32], spent: &[TxOut], lock: &Lock, form: &Form) -> [u8; 32] {
        let total: u128 =
            spent.iter().filter(|o| (o.lock_type, o.lock_data) == *lock).map(|o| u128::from(o.amount)).sum();
        auth_message(chain_id, &self.txid(), form.byte(), lock, total, form.extra())
    }

    /// Whether the form of every witness is valid for the state of its lock in a block of height `height`
    /// (spec/pq-locks.md section 6), and the new lock states, in input order. `state` gives the entry of a lock
    /// in the table as it stood before the block. With `pq` false nothing is checked and nothing changes.
    pub fn check_forms(
        &self,
        spent: &[TxOut],
        pq: bool,
        height: u32,
        state: impl Fn(&Lock) -> Option<LockState>,
    ) -> Result<Vec<(Lock, LockState)>, (usize, String)> {
        let mut changes = Vec::new();
        if !pq {
            return Ok(changes);
        }
        for (i, role) in self.roles(spent, pq)?.iter().enumerate() {
            let lock: Lock = (spent[i].lock_type, spent[i].lock_data);
            let held = state(&lock);
            // The key that spends the lock now: its entry, or for a type 3 lock without one its lock data.
            let current = match held {
                Some(LockState::Key(k)) => Some(k),
                None if lock.0 == LOCK_KEYED => Some(lock.1),
                _ => None,
            };
            let refuse = |why: &str| Err((i, why.to_string()));
            let form = match role {
                Role::Own if lock.0 == LOCK_SINGLE && held.is_some() => {
                    return refuse("the lock no longer takes Ed25519 signatures");
                }
                Role::Own | Role::Covered => continue,
                Role::First(form) => form,
            };
            match (*form, held) {
                (Form::Close { .. }, None) if lock.0 == LOCK_SINGLE => {
                    changes.push((lock, LockState::Closed(height)));
                }
                (Form::Close { .. }, _) => return refuse("only an open type 1 lock can be closed"),
                (Form::Attach { commit, .. }, Some(LockState::Closed(c))) => {
                    if height < c.saturating_add(ATTACH_DELAY) {
                        return refuse("a key is attached 100 blocks after the close, not before");
                    }
                    changes.push((lock, LockState::Key(key32(commit))));
                }
                (Form::Attach { .. }, _) => return refuse("a key is attached to a closed lock"),
                (Form::Spend { alg, key, .. }, _) | (Form::Rotate { alg, key, .. }, _) => {
                    if current != Some(keys::commit(alg, key)) {
                        return refuse("the key is not the key of the lock");
                    }
                    if let Form::Rotate { commit, .. } = *form {
                        changes.push((lock, LockState::Key(key32(commit))));
                    }
                }
            }
        }
        Ok(changes)
    }

    /// Whether every signature and every proof of the transaction verifies (spec/node.md section 5.2 and
    /// spec/pq-locks.md section 6). No lock state is read: `check_forms` tells whether the form fits its lock.
    pub fn check_proofs(&self, chain_id: &[u8; 32], spent: &[TxOut], pq: bool) -> Result<(), (usize, String)> {
        for (i, role) in self.roles(spent, pq)?.iter().enumerate() {
            let lock: Lock = (spent[i].lock_type, spent[i].lock_data);
            let form = match role {
                Role::Own => {
                    self.check_witness(chain_id, i as u32, &spent[i]).map_err(|why| (i, why))?;
                    continue;
                }
                Role::Covered => continue,
                Role::First(form) => form,
            };
            let auth = self.auth_of(chain_id, spent, &lock, form);
            let ok = match *form {
                Form::Close { key, sig } => {
                    *blake3::hash(key).as_bytes() == lock.1
                        && VerifyingKey::from_bytes(&key32(key)).is_ok_and(|vk| {
                            vk.verify(&auth, &Signature::from_bytes(sig.try_into().expect("64 bytes"))).is_ok()
                        })
                }
                Form::Attach { half, proof, .. } => {
                    let half = key32(half);
                    lock_of_key_half(&half) == lock.1 && neb_seed_proof::verify(proof, &half, &auth)
                }
                Form::Spend { alg, key, sig } | Form::Rotate { alg, key, sig, .. } => {
                    keys::verify(alg, key, &auth, sig)
                }
            };
            if !ok {
                return Err((i, "the signature or the proof of the form does not verify".into()));
            }
        }
        Ok(())
    }
}

/// The witness of each form, for a wallet and for the tests. The signature or the proof is over `auth_message`
/// with the same form, lock, total and commitment.
pub mod witness {
    use super::*;

    pub fn close(public_key: &[u8; 32], sig: &[u8; 64]) -> Vec<u8> {
        [&[FORM_CLOSE][..], public_key, sig].concat()
    }

    pub fn attach(half: &[u8; 32], commit: &[u8; 32], proof: &[u8]) -> Vec<u8> {
        [&[FORM_ATTACH][..], half, commit, proof].concat()
    }

    pub fn spend(alg: u8, public_key: &[u8], sig: &[u8]) -> Vec<u8> {
        [&[FORM_SPEND, alg][..], public_key, sig].concat()
    }

    pub fn rotate(alg: u8, public_key: &[u8], commit: &[u8; 32], sig: &[u8]) -> Vec<u8> {
        [&[FORM_ROTATE, alg][..], public_key, commit, sig].concat()
    }
}
