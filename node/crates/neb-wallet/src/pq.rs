//! The keys of the wallet for the locks that a key spends (spec/pq-locks.md): the two type 3 addresses of a wallet
//! key, the key attached to its type 1 address, and the witness forms that spend them.
//!
//! Every key comes from the 32-byte secret of a wallet key and the chain id, so a wallet restored from its secret
//! has the same addresses. The signatures keep no count: a key signs as often as it is asked to.

use std::collections::BTreeMap;
use std::collections::btree_map::Entry;

use ed25519_dalek::Signer as _;
use neb_chain::auth::{FORM_ATTACH, FORM_CLOSE, FORM_SPEND, auth_message, witness};
use neb_chain::keys::{self, ALG_ED25519_ML_DSA, ALG_SLH_DSA};
use neb_chain::tx::{LOCK_KEYED, LOCK_MULTISIG, LOCK_SINGLE, Transaction, TxIn, TxOut};
use neb_chain::{Lock, LockState};
use neb_json::Value;
use neb_seed_proof::{key_half, prove};

use crate::rpc::RpcClient;
use crate::utxos::UNKNOWN_METHOD;
use crate::wallet::{DUST, FEE, OwnedUtxo, SelectError, Wallet, WalletError, WalletKey, hex, hex32};
use crate::wallet::{own_witness_len, sign_own};

/// The fee of a transaction that carries a seed proof and nothing else of size: more than its bytes.
pub const PROOF_FEE: u64 = 70_000;

fn derive(context: &str, secret: &[u8; 32], chain_id: &[u8; 32]) -> [u8; 32] {
    blake3::derive_key(context, &[&secret[..], chain_id].concat())
}

/// The keys of one wallet key on one chain, and the type 3 locks they spend.
pub struct PqKeys {
    /// Lock data of the address spent by an Ed25519 signature and an ML-DSA-65 signature together.
    pub pair_lock: [u8; 32],
    /// Lock data of the address spent by an SLH-DSA signature.
    pub slh_dsa_lock: [u8; 32],
    // The Ed25519 key of the pair is not the key of the type 1 address: an attach publishes half of that one.
    ed25519_seed: [u8; 32],
    ml_dsa_seed: [u8; 32],
    slh_dsa_seed: [u8; 48],
    pair_public: Vec<u8>,
    slh_dsa_public: [u8; keys::SLH_DSA_PUBLIC_KEY_BYTES],
}

impl PqKeys {
    pub fn of(secret: &[u8; 32], chain_id: &[u8; 32]) -> PqKeys {
        let ed25519_seed = derive("neb-wallet v1 pair ed25519 key", secret, chain_id);
        let ml_dsa_seed = derive("neb-wallet v1 pair ml-dsa-65 key", secret, chain_id);
        let mut slh_dsa_seed = [0u8; 48];
        slh_dsa_seed[..32].copy_from_slice(&derive("neb-wallet v1 slh-dsa key", secret, chain_id));
        slh_dsa_seed[32..].copy_from_slice(&derive("neb-wallet v1 slh-dsa public seed", secret, chain_id)[..16]);
        let pair_public = keys::pair_public(&ed25519_seed, &ml_dsa_seed);
        let slh_dsa_public = keys::slh_dsa_public(&slh_dsa_seed);
        PqKeys {
            pair_lock: keys::commit(ALG_ED25519_ML_DSA, &pair_public),
            slh_dsa_lock: keys::commit(ALG_SLH_DSA, &slh_dsa_public),
            ed25519_seed,
            ml_dsa_seed,
            slh_dsa_seed,
            pair_public,
            slh_dsa_public,
        }
    }

    /// The commitment of the key of algorithm `alg`: the lock data of its address, and what `attach` gives a
    /// type 1 lock.
    pub fn commit(&self, alg: u8) -> [u8; 32] {
        if alg == ALG_SLH_DSA { self.slh_dsa_lock } else { self.pair_lock }
    }

    fn public(&self, alg: u8) -> &[u8] {
        if alg == ALG_SLH_DSA { &self.slh_dsa_public } else { &self.pair_public }
    }

    fn sign(&self, alg: u8, msg: &[u8; 32]) -> Result<Vec<u8>, String> {
        if alg == ALG_SLH_DSA {
            keys::slh_dsa_sign(&self.slh_dsa_seed, msg)
        } else {
            keys::pair_sign(&self.ed25519_seed, &self.ml_dsa_seed, msg)
        }
    }
}

/// The state of `lock` at the tip of the node (`getlock`): `None` for a type 1 lock that Ed25519 spends. A node
/// without the call has no lock state: its type 1 locks are open.
pub fn lock_state(client: &RpcClient, lock: &Lock) -> Result<Option<LockState>, WalletError> {
    match client.call("getlock", lock_state_params(lock)) {
        Ok(answer) => read_lock_state(&answer),
        Err(text) if text.ends_with(UNKNOWN_METHOD) => Ok(None),
        Err(text) => Err(WalletError::Rpc(text)),
    }
}

/// The parameters of `getlock` for `lock`, for a wallet that reaches the node by its own means.
pub fn lock_state_params(lock: &Lock) -> Vec<Value> {
    vec![Value::Number(i64::from(lock.0)), Value::String(hex(&lock.1))]
}

/// Reads the answer of `getlock`.
pub fn read_lock_state(answer: &Value) -> Result<Option<LockState>, WalletError> {
    let rpc = |text: &str| WalletError::Rpc(format!("getlock: {text}"));
    match answer.get("state").and_then(Value::as_str) {
        Some("open") => Ok(None),
        Some("closed") => {
            let height = answer.get("height").and_then(Value::as_i64).and_then(|h| u32::try_from(h).ok());
            Ok(Some(LockState::Closed(height.ok_or_else(|| rpc("no height"))?)))
        }
        Some("key") => {
            let key = answer.get("key").and_then(Value::as_str).and_then(hex32);
            Ok(Some(LockState::Key(key.ok_or_else(|| rpc("no key"))?)))
        }
        _ => Err(rpc("no state")),
    }
}

/// How the inputs of one lock are authorized.
enum Plan {
    /// Each input by its own Ed25519 witness: a type 1 lock that is open, or a 1-of-1 multisig lock.
    Own,
    /// The first input by a signature of algorithm `alg` of wallet key `key`.
    Keyed { key: usize, alg: u8 },
}

/// Bytes of the witness of an input: `first` tells whether it is the first input of its lock in the transaction.
fn witness_len(plan: &Plan, lock_type: u8, first: bool) -> usize {
    match plan {
        Plan::Own => own_witness_len(lock_type),
        _ if !first => 0,
        Plan::Keyed { alg, .. } => 2 + keys::public_key_len(*alg).unwrap_or(0) + keys::signature_len(*alg).unwrap_or(0),
    }
}

fn lock_of(utxo: &OwnedUtxo) -> Lock {
    (utxo.lock_type, utxo.lock_data)
}

/// Signs the transactions of a wallet on a chain where the locks have states: Ed25519 for an open lock, one
/// witness form per lock otherwise.
pub struct Signer {
    chain_id: [u8; 32],
    /// The height of the block the transaction is made for.
    next_height: u32,
    states: BTreeMap<Lock, Option<LockState>>,
    /// The keys of each wallet key, in the order of the wallet keys.
    pq: Vec<PqKeys>,
}

impl Signer {
    /// A signer for transactions that spend outputs of `utxos`: asks the node for the state of each of their
    /// locks.
    pub fn new(
        wallet: &Wallet,
        client: &RpcClient,
        chain_id: [u8; 32],
        next_height: u32,
        utxos: &[OwnedUtxo],
    ) -> Result<Signer, WalletError> {
        Signer::with_states(wallet, chain_id, next_height, utxos, |lock| lock_state(client, lock))
    }

    /// The same signer for a wallet that reaches the node by its own means: `state_of` gives the state of a lock
    /// at the tip, as `lock_state` does.
    pub fn with_states(
        wallet: &Wallet,
        chain_id: [u8; 32],
        next_height: u32,
        utxos: &[OwnedUtxo],
        state_of: impl Fn(&Lock) -> Result<Option<LockState>, WalletError>,
    ) -> Result<Signer, WalletError> {
        let mut states = BTreeMap::new();
        for lock in utxos.iter().map(lock_of).filter(|lock| lock.0 != LOCK_MULTISIG) {
            if let Entry::Vacant(state) = states.entry(lock) {
                state.insert(state_of(&lock)?);
            }
        }
        let pq = wallet.keys.iter().map(|k| PqKeys::of(&k.secret, &chain_id)).collect();
        Ok(Signer { chain_id, next_height, states, pq })
    }

    /// Whether the wallet can spend `utxo` now: not while its lock is closed and has no key.
    pub fn spendable(&self, utxo: &OwnedUtxo) -> bool {
        !matches!(self.states.get(&lock_of(utxo)), Some(Some(LockState::Closed(_))))
    }

    fn plan(&self, wallet: &Wallet, lock: &Lock) -> Result<Plan, WalletError> {
        let current = match (lock.0, self.states.get(lock).copied().flatten()) {
            (LOCK_KEYED, None) => lock.1,
            (LOCK_SINGLE | LOCK_KEYED, Some(LockState::Key(commit))) => commit,
            (LOCK_SINGLE, Some(LockState::Closed(_))) => {
                return Err(WalletError::Sign("the address is closed and has no key yet: run `attach`".into()));
            }
            _ => return Ok(Plan::Own),
        };
        let key = if lock.0 == LOCK_SINGLE {
            wallet.keys.iter().position(|k| k.lock_data == lock.1)
        } else {
            self.pq.iter().position(|p| p.pair_lock == lock.1 || p.slh_dsa_lock == lock.1)
        };
        let key = key.ok_or(WalletError::MissingKey(lock.1))?;
        [ALG_ED25519_ML_DSA, ALG_SLH_DSA]
            .into_iter()
            .find(|&alg| self.pq[key].commit(alg) == current)
            .map(|alg| Plan::Keyed { key, alg })
            .ok_or_else(|| WalletError::Sign("the key that spends the address is not a key of this wallet".into()))
    }

    /// The size that `tx`, which spends `inputs` and has no witness yet, has once `sign` gave it its witnesses.
    pub fn planned_size(&self, wallet: &Wallet, tx: &Transaction, inputs: &[OwnedUtxo]) -> Result<usize, WalletError> {
        let mut size = tx.encode().len();
        for (i, utxo) in inputs.iter().enumerate() {
            let lock = lock_of(utxo);
            let first = !inputs[..i].iter().any(|u| lock_of(u) == lock);
            let len = witness_len(&self.plan(wallet, &lock)?, lock.0, first);
            // The length of a witness is a varint: one byte below 253, then three, then five.
            size += len + [0xFD, 0x1_0000].iter().filter(|&&from| len >= from).count() * 2;
        }
        Ok(size)
    }

    /// Gives `tx`, which spends `inputs` in that order, its witnesses, then checks them with the routines of the
    /// node.
    pub fn sign(&self, wallet: &Wallet, tx: &mut Transaction, inputs: &[OwnedUtxo]) -> Result<(), WalletError> {
        let (chain_id, txid) = (self.chain_id, tx.txid());
        for (i, utxo) in inputs.iter().enumerate() {
            let lock = lock_of(utxo);
            match self.plan(wallet, &lock)? {
                Plan::Own => sign_own(wallet, tx, i, utxo, &chain_id)?,
                Plan::Keyed { .. } if inputs[..i].iter().any(|u| lock_of(u) == lock) => {}
                Plan::Keyed { key, alg } => {
                    let total: u128 = inputs.iter().filter(|u| lock_of(u) == lock).map(|u| u128::from(u.amount)).sum();
                    let auth = auth_message(&chain_id, &txid, FORM_SPEND, &lock, total, &[]);
                    let sig = self.pq[key].sign(alg, &auth).map_err(WalletError::Sign)?;
                    tx.inputs[i].witness = witness::spend(alg, self.pq[key].public(alg), &sig);
                }
            }
        }
        let spent: Vec<TxOut> = inputs.iter().map(OwnedUtxo::as_txout).collect();
        let refused = |(index, why): (usize, String)| WalletError::Sign(format!("input {index}: {why}"));
        let state = |lock: &Lock| self.states.get(lock).copied().flatten();
        tx.check_forms(&spent, true, self.next_height, state).map_err(refused)?;
        tx.check_proofs(&chain_id, &spent, true).map_err(refused)
    }
}

/// A transaction that spends `utxo`, an output of the type 1 lock of `key`, back to that lock less `fee`.
fn back_to_lock(key: &WalletKey, utxo: &OwnedUtxo, fee: u64) -> Result<Transaction, WalletError> {
    if lock_of(utxo) != (LOCK_SINGLE, key.lock_data) {
        return Err(WalletError::MissingKey(utxo.lock_data));
    }
    let short = SelectError::Insufficient { available: utxo.amount, needed: fee + DUST };
    let amount = utxo.amount.checked_sub(fee).filter(|a| *a >= DUST).ok_or(WalletError::Select(short))?;
    Ok(Transaction {
        version: 1,
        inputs: vec![TxIn { prev_txid: utxo.outpoint.txid, prev_index: utxo.outpoint.index, witness: Vec::new() }],
        outputs: vec![TxOut { amount, lock_type: LOCK_SINGLE, lock_data: key.lock_data }],
    })
}

/// The transaction that closes the type 1 lock of `key` to Ed25519 signatures (spec/pq-locks.md section 6.1).
pub fn close(key: &WalletKey, utxo: &OwnedUtxo, chain_id: &[u8; 32]) -> Result<Transaction, WalletError> {
    let mut tx = back_to_lock(key, utxo, FEE)?;
    let auth = auth_message(chain_id, &tx.txid(), FORM_CLOSE, &lock_of(utxo), utxo.amount.into(), &[]);
    tx.inputs[0].witness = witness::close(&key.signing.verifying_key().to_bytes(), &key.signing.sign(&auth).to_bytes());
    Ok(tx)
}

/// The transaction that gives the closed type 1 lock of `key` the key of commitment `commit`, with the proof of
/// the seed of `key` (spec/pq-locks.md section 6.2). It pays `PROOF_FEE`.
pub fn attach(
    key: &WalletKey,
    utxo: &OwnedUtxo,
    chain_id: &[u8; 32],
    commit: &[u8; 32],
) -> Result<Transaction, WalletError> {
    let mut tx = back_to_lock(key, utxo, PROOF_FEE)?;
    let auth = auth_message(chain_id, &tx.txid(), FORM_ATTACH, &lock_of(utxo), utxo.amount.into(), commit);
    let proof = prove(&key.secret, &auth).map_err(WalletError::Sign)?;
    tx.inputs[0].witness = witness::attach(&key_half(&key.secret), commit, &proof);
    if tx.encode().len() as u64 > PROOF_FEE {
        return Err(WalletError::Sign("the proof is larger than its fee covers".into()));
    }
    Ok(tx)
}

#[cfg(test)]
mod tests {
    use super::*;

    // The keys of one secret differ by chain and by algorithm, and a secret gives the same keys again.
    #[test]
    fn the_keys_of_a_secret_depend_on_the_chain() {
        let (secret, a, b) = ([5u8; 32], [1u8; 32], [2u8; 32]);
        let (on_a, again, on_b) = (PqKeys::of(&secret, &a), PqKeys::of(&secret, &a), PqKeys::of(&secret, &b));
        assert_eq!((on_a.pair_lock, on_a.slh_dsa_lock), (again.pair_lock, again.slh_dsa_lock));
        assert_ne!(on_a.pair_lock, on_b.pair_lock);
        assert_ne!(on_a.slh_dsa_lock, on_b.slh_dsa_lock);
        assert_ne!(on_a.pair_lock, on_a.slh_dsa_lock);
        // The Ed25519 key of the pair is not the key of the type 1 address of the secret.
        assert_ne!(on_a.pair_public[..32], WalletKey::from_secret(secret).signing.verifying_key().to_bytes());
        for alg in [ALG_ED25519_ML_DSA, ALG_SLH_DSA] {
            assert_eq!(keys::commit(alg, on_a.public(alg)), on_a.commit(alg));
            let sig = on_a.sign(alg, &[7u8; 32]).unwrap();
            assert!(keys::verify(alg, on_a.public(alg), &[7u8; 32], &sig));
            assert!(!keys::verify(alg, on_b.public(alg), &[7u8; 32], &sig));
        }
    }

    // The fee of a payment is planned on witness sizes: they are the sizes of the witnesses the chain reads.
    #[test]
    fn the_planned_witness_sizes_are_those_of_the_specification() {
        let keyed = |alg| Plan::Keyed { key: 0, alg };
        assert_eq!(witness_len(&keyed(ALG_ED25519_ML_DSA), LOCK_KEYED, true), 5359);
        assert_eq!(witness_len(&keyed(ALG_SLH_DSA), LOCK_KEYED, true), 7890);
        assert_eq!(witness_len(&keyed(ALG_SLH_DSA), LOCK_SINGLE, false), 0);
        assert_eq!(
            (witness_len(&Plan::Own, LOCK_SINGLE, false), witness_len(&Plan::Own, LOCK_MULTISIG, true)),
            (96, 99)
        );
        let proof = prove(&[3u8; 32], &[4u8; 32]).unwrap();
        assert!(proof.len() + 300 < PROOF_FEE as usize, "{}", proof.len());
    }
}
