//! The mempool under spec/pq-locks.md: a type 3 output from the height of the rule on, a witness form checked
//! against the state of its lock, and a transaction that a change of key made invalid.

use ed25519_dalek::{Signer, SigningKey};
use neb_chain::auth::{FORM_ROTATE, FORM_SPEND, Lock, auth_message, witness};
use neb_chain::demo;
use neb_chain::keys::{self, ALG_ED25519_ML_DSA};
use neb_chain::state::{ChainState, OutPoint, project_share, subsidy};
use neb_chain::tx::{COIN, LOCK_KEYED, Transaction, TxIn, TxOut};

use crate::mempool::{Mempool, MempoolError};

const T0: u32 = 1_800_000_000;

/// A chain of 100 blocks whose genesis output belongs to the Ed25519 key `owner`; the rule starts at `pq_from`.
fn chain(owner: &SigningKey, pq_from: u32) -> ChainState {
    let mut params = demo::demo_params(T0, demo::PROJECT_LOCK);
    params.pq_from = Some(pq_from);
    let lock = *blake3::hash(&owner.verifying_key().to_bytes()).as_bytes();
    let mut state = ChainState::from_genesis(params, demo::genesis_to(T0, lock)).expect("genesis");
    state.verify_pow = false;
    for _ in 0..100 {
        connect(&mut state, Vec::new());
    }
    state
}

fn connect(state: &mut ChainState, txs: Vec<Transaction>) {
    let height = state.height() + 1;
    let reward = subsidy(height);
    let mut all = vec![demo::coinbase(height, demo::MINER_LOCK, demo::PROJECT_LOCK, reward - project_share(reward))];
    all.extend(txs);
    state
        .connect_block(&demo::block(state.tip_id(), state.tip_time() + 60, 0xC280_0000, height, all))
        .expect("connect");
}

/// A transaction that spends `input` into one output of `amount` per lock of `to`, without a witness.
fn tx(input: OutPoint, amount: u64, to: &[Lock]) -> Transaction {
    Transaction {
        version: 1,
        inputs: vec![TxIn { prev_txid: input.txid, prev_index: input.index, witness: Vec::new() }],
        outputs: to.iter().map(|l| TxOut { amount, lock_type: l.0, lock_data: l.1 }).collect(),
    }
}

/// The message of `form` for the one input of `tx`, which spends an output of `lock`.
fn auth(state: &ChainState, tx: &Transaction, form: u8, lock: &Lock, extra: &[u8]) -> [u8; 32] {
    let input = OutPoint { txid: tx.inputs[0].prev_txid, index: tx.inputs[0].prev_index };
    let total = u128::from(state.utxo(&input).expect("unspent output").amount);
    auth_message(&state.chain_id, &tx.txid(), form, lock, total, extra)
}

/// The Ed25519 seed and the ML-DSA-65 seed of a key of algorithm 2.
type Key = ([u8; 32], [u8; 32]);

fn public(key: &Key) -> Vec<u8> {
    keys::pair_public(&key.0, &key.1)
}

fn sign(key: &Key, msg: &[u8; 32]) -> Vec<u8> {
    keys::pair_sign(&key.0, &key.1, msg).expect("signature")
}

fn spend(state: &ChainState, input: OutPoint, lock: Lock, key: &Key) -> Transaction {
    let mut tx = tx(input, COIN / 2, &[lock]);
    let auth = auth(state, &tx, FORM_SPEND, &lock, &[]);
    tx.inputs[0].witness = witness::spend(ALG_ED25519_ML_DSA, &public(key), &sign(key, &auth));
    tx
}

#[test]
fn a_transaction_that_a_change_of_key_made_invalid_leaves_the_pool() {
    let owner = SigningKey::from_bytes(&[9u8; 32]);
    let (old, new): (Key, Key) = (([1u8; 32], [3u8; 32]), ([2u8; 32], [4u8; 32]));
    let lock: Lock = (LOCK_KEYED, keys::commit(ALG_ED25519_ML_DSA, &public(&old)));
    let owner_lock = *blake3::hash(&owner.verifying_key().to_bytes()).as_bytes();
    let genesis_out = OutPoint { txid: demo::genesis_to(T0, owner_lock).txs[0].txid(), index: 0 };
    let fund_on = |state: &ChainState| {
        let mut fund = tx(genesis_out, COIN, &[lock, lock, lock]);
        let spent = state.utxo(&genesis_out).expect("genesis output").as_txout();
        let sig = owner.sign(&fund.sighash(&state.chain_id, 0, &spent));
        fund.inputs[0].witness = [&owner.verifying_key().to_bytes()[..], &sig.to_bytes()].concat();
        fund
    };

    // One block before the height the pool takes no type 3 output; at the height it does.
    let early = chain(&owner, 102);
    let mut pool = Mempool::with_limit(10_000_000);
    assert_eq!(pool.accept(&early, &fund_on(&early)), Err(MempoolError::Shape("unknown lock type")));
    let mut state = chain(&owner, 101);
    let fund = fund_on(&state);
    pool.accept(&state, &fund).expect("a type 3 output at the height of the rule");
    connect(&mut state, vec![fund.clone()]);
    pool.remove_confirmed(std::slice::from_ref(&fund));
    let out = |index| OutPoint { txid: fund.txid(), index };

    let next = keys::commit(ALG_ED25519_ML_DSA, &public(&new));
    let mut rotate = tx(out(0), COIN / 2, &[lock]);
    let message = auth(&state, &rotate, FORM_ROTATE, &lock, &next);
    rotate.inputs[0].witness = witness::rotate(ALG_ED25519_ML_DSA, &public(&old), &next, &sign(&old, &message));
    let by_old = spend(&state, out(1), lock, &old);
    let by_new = spend(&state, out(1), lock, &new);
    assert!(matches!(pool.accept(&state, &by_new), Err(MempoolError::Witness { index: 0, .. })));
    pool.accept(&state, &rotate).expect("rotate");
    pool.accept(&state, &by_old).expect("the key of the lock spends");
    assert_eq!(pool.candidates(&state, 1_000_000).len(), 2);

    // The rotation is in a block: the spend by the old key fits no block any more.
    connect(&mut state, vec![rotate.clone()]);
    pool.remove_confirmed(std::slice::from_ref(&rotate));
    assert!(pool.candidates(&state, 1_000_000).is_empty());
    // The same payment signed by the new key has the same txid: the stale one is in its way.
    assert_eq!(pool.accept(&state, &by_new), Err(MempoolError::Duplicate(by_new.txid())));
    pool.drop_stale(&state);
    assert!(pool.is_empty());
    pool.accept(&state, &by_new).expect("the new key spends the output the stale transaction named");
    assert!(matches!(
        pool.accept(&state, &spend(&state, out(2), lock, &old)),
        Err(MempoolError::Witness { index: 0, .. })
    ));
}
