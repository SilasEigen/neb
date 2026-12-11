//! Tests of spec/pq-locks.md on a chain without target comparison: the height of the rule, the two signature
//! algorithms of a type 3 lock, the four witness forms and what they do to the state of a lock, a block that is
//! disconnected, and the state written to bytes.

use ed25519_dalek::{Signer, SigningKey};
use neb_seed_proof::neb::lock_of_seed;
use neb_seed_proof::{key_half, prove};

use crate::auth::{
    ATTACH_DELAY, FORM_ATTACH, FORM_CLOSE, FORM_ROTATE, FORM_SPEND, Lock, LockState, auth_message, witness,
};
use crate::block::Block;
use crate::demo;
use crate::keys::{self, ALG_ED25519_ML_DSA, ALG_SLH_DSA};
use crate::state::{ChainState, OutPoint, project_share, subsidy};
use crate::tx::{LOCK_KEYED, LOCK_SINGLE, Transaction, TxIn, TxOut};

const T0: u32 = 1_800_000_000;
/// The wallet seed whose type 1 lock receives the genesis output.
const SEED_A: [u8; 32] = [0xA1; 32];
const SEED_B: [u8; 32] = [0xB2; 32];
/// What each output of these tests holds; the rest of an input is the fee.
const AMOUNT: u64 = 1000;
/// What each output of the transaction that spends the genesis output holds.
const FUNDED: u64 = 10 * AMOUNT;

fn lock_a() -> Lock {
    (LOCK_SINGLE, lock_of_seed(&SEED_A))
}

/// A key of one of the two algorithms, from the seeds a wallet would hold.
#[derive(Clone, Copy)]
enum Key {
    Slh([u8; 48]),
    Pair([u8; 32], [u8; 32]),
}

impl Key {
    fn alg(&self) -> u8 {
        match self {
            Key::Slh(_) => ALG_SLH_DSA,
            Key::Pair(..) => ALG_ED25519_ML_DSA,
        }
    }

    fn public(&self) -> Vec<u8> {
        match self {
            Key::Slh(seed) => keys::slh_dsa_public(seed).to_vec(),
            Key::Pair(ed, ml) => keys::pair_public(ed, ml),
        }
    }

    fn sign(&self, msg: &[u8; 32]) -> Vec<u8> {
        match self {
            Key::Slh(seed) => keys::slh_dsa_sign(seed, msg).expect("signature"),
            Key::Pair(ed, ml) => keys::pair_sign(ed, ml, msg).expect("signature"),
        }
    }

    fn commit(&self) -> [u8; 32] {
        keys::commit(self.alg(), &self.public())
    }

    /// The type 3 lock of the key.
    fn lock(&self) -> Lock {
        (LOCK_KEYED, self.commit())
    }
}

/// An Ed25519 and ML-DSA-65 key: the fast signer of the two, used wherever the algorithm does not matter.
fn pair_key(secret: u8) -> Key {
    Key::Pair([secret; 32], [secret ^ 0xFF; 32])
}

fn out(lock: Lock) -> TxOut {
    TxOut { amount: AMOUNT, lock_type: lock.0, lock_data: lock.1 }
}

fn op(tx: &Transaction, index: u32) -> OutPoint {
    OutPoint { txid: tx.txid(), index }
}

/// A transaction that spends `inputs` into one output of `AMOUNT` per lock of `to`, without witnesses.
fn tx(inputs: &[OutPoint], to: &[Lock]) -> Transaction {
    Transaction {
        version: 1,
        inputs: inputs.iter().map(|o| TxIn { prev_txid: o.txid, prev_index: o.index, witness: Vec::new() }).collect(),
        outputs: to.iter().map(|&lock| out(lock)).collect(),
    }
}

struct Chain {
    state: ChainState,
    /// The best chain from the genesis block on.
    blocks: Vec<Block>,
}

impl Chain {
    /// A chain of 100 blocks, so the genesis output is mature, whose genesis pays the type 1 lock of `SEED_A`.
    fn new(pq_from: Option<u32>) -> Chain {
        let mut params = demo::demo_params(T0, demo::PROJECT_LOCK);
        params.pq_from = pq_from;
        let genesis = demo::genesis_to(T0, lock_a().1);
        let mut state = ChainState::from_genesis(params, genesis.clone()).expect("genesis");
        state.verify_pow = false;
        let mut chain = Chain { state, blocks: vec![genesis] };
        chain.grow(100);
        chain
    }

    fn next(&self, txs: Vec<Transaction>) -> Block {
        let height = self.state.height() + 1;
        let reward = subsidy(height);
        let mut all =
            vec![demo::coinbase(height, demo::MINER_LOCK, demo::PROJECT_LOCK, reward - project_share(reward))];
        all.extend(txs);
        demo::block(self.state.tip_id(), self.state.tip_time() + 60, 0xC280_0000, height, all)
    }

    fn add(&mut self, txs: Vec<Transaction>) {
        let block = self.next(txs);
        self.state.connect_block(&block).expect("the block connects");
        self.blocks.push(block);
    }

    fn grow(&mut self, count: u32) {
        for _ in 0..count {
            self.add(Vec::new());
        }
    }

    /// Why a block with `txs` is refused; the state is left as it was.
    fn refused(&mut self, txs: Vec<Transaction>) -> String {
        let (block, tip) = (self.next(txs), self.state.tip_id());
        let why = format!("{:?}", self.state.connect_block(&block).expect_err("the block is refused"));
        assert_eq!(self.state.tip_id(), tip);
        why
    }

    fn undo(&mut self) {
        self.state.disconnect_tip().expect("disconnect");
        self.blocks.pop();
    }

    fn spent(&self, tx: &Transaction) -> Vec<TxOut> {
        let of = |i: &TxIn| OutPoint { txid: i.prev_txid, index: i.prev_index };
        tx.inputs.iter().map(|i| self.state.utxo(&of(i)).expect("unspent output").as_txout()).collect()
    }

    /// The message of `form` for the inputs of `lock` in `tx`.
    fn auth(&self, tx: &Transaction, form: u8, lock: Lock, extra: &[u8]) -> [u8; 32] {
        let total =
            self.spent(tx).iter().filter(|o| (o.lock_type, o.lock_data) == lock).map(|o| o.amount as u128).sum();
        auth_message(&self.state.chain_id, &tx.txid(), form, &lock, total, extra)
    }

    /// Gives input `index` of `tx` the 96-byte witness of the Ed25519 key of `seed`.
    fn legacy(&self, tx: &mut Transaction, index: usize, seed: &[u8; 32]) {
        let key = SigningKey::from_bytes(seed);
        let msg = tx.sighash(&self.state.chain_id, index as u32, &self.spent(tx)[index]);
        tx.inputs[index].witness = [&key.verifying_key().to_bytes()[..], &key.sign(&msg).to_bytes()].concat();
    }

    /// Gives input `index` of `tx` a spend by `key` for its lock.
    fn spend(&self, tx: &mut Transaction, index: usize, key: &Key) {
        let spent = &self.spent(tx)[index];
        let auth = self.auth(tx, FORM_SPEND, (spent.lock_type, spent.lock_data), &[]);
        tx.inputs[index].witness = witness::spend(key.alg(), &key.public(), &key.sign(&auth));
    }

    /// A transaction that closes the lock of `seed` by spending `input`, signed by the Ed25519 key of `signer`.
    fn close(&self, input: OutPoint, seed: &[u8; 32], signer: &[u8; 32]) -> Transaction {
        let lock = (LOCK_SINGLE, lock_of_seed(seed));
        let mut close = tx(&[input], &[lock]);
        let key = SigningKey::from_bytes(signer);
        let auth = self.auth(&close, FORM_CLOSE, lock, &[]);
        close.inputs[0].witness = witness::close(&key.verifying_key().to_bytes(), &key.sign(&auth).to_bytes());
        close
    }

    /// The transaction that splits the genesis output between `locks`, signed by `SEED_A`.
    fn fund(&self, locks: &[Lock]) -> Transaction {
        let mut fund = tx(&[OutPoint { txid: self.blocks[0].txs[0].txid(), index: 0 }], locks);
        fund.outputs.iter_mut().for_each(|o| o.amount = FUNDED);
        self.legacy(&mut fund, 0, &SEED_A);
        fund
    }
}

// Below the height a type 3 output and a witness form are refused; from the height on both are valid. On a
// network without the height they never are.
#[test]
fn the_rule_starts_at_its_height() {
    let key = pair_key(1);
    for from in [Some(102), None] {
        let mut chain = Chain::new(from);
        let to_type_3 = chain.fund(&[key.lock(), lock_a()]);
        assert!(chain.refused(vec![to_type_3.clone()]).contains("unknown lock type"));
        let close = chain.close(op(&chain.blocks[0].txs[0], 0), &SEED_A, &SEED_A);
        assert!(chain.refused(vec![close.clone()]).contains("Witness"));

        chain.grow(1);
        if from.is_none() {
            assert!(chain.refused(vec![to_type_3]).contains("unknown lock type"));
            assert!(chain.refused(vec![close]).contains("Witness"));
            continue;
        }
        chain.add(vec![to_type_3.clone()]);
        chain.add(vec![chain.close(op(&to_type_3, 1), &SEED_A, &SEED_A)]);
        assert_eq!(chain.state.lock_state(&lock_a()), Some(LockState::Closed(103)));
    }
}

// One signature authorizes every input of a lock; the two algorithms spend in one transaction; the sizes are those
// of spec/pq-locks.md section 9.
#[test]
fn a_type_3_lock_is_spent_by_one_signature_for_all_its_inputs() {
    let mut chain = Chain::new(Some(101));
    let (slh, pair) = (Key::Slh([1u8; 48]), pair_key(2));
    let (h, m) = (slh.lock(), pair.lock());
    let fund = chain.fund(&[h, h, h, m, m]);
    chain.add(vec![fund.clone()]);
    assert_eq!(chain.state.lock_state(&h), None);

    // A payment of one input and two outputs, by each algorithm.
    let mut by_slh = tx(&[op(&fund, 0)], &[h, m]);
    chain.spend(&mut by_slh, 0, &slh);
    assert_eq!((by_slh.inputs[0].witness.len(), by_slh.encode().len()), (7890, 8014));
    let mut by_pair = tx(&[op(&fund, 3)], &[h, m]);
    chain.spend(&mut by_pair, 0, &pair);
    assert_eq!((by_pair.inputs[0].witness.len(), by_pair.encode().len()), (5359, 5483));

    // Two inputs of the SLH-DSA lock around one of the other lock: the third input is covered by the first.
    let mut both = tx(&[op(&fund, 1), op(&fund, 4), op(&fund, 2)], &[h]);
    chain.spend(&mut both, 0, &slh);
    chain.spend(&mut both, 1, &pair);

    let mut twice = both.clone();
    twice.inputs[2].witness = both.inputs[0].witness.clone();
    assert!(chain.refused(vec![twice]).contains("the witness must be empty"));
    // A signature for the amount of one input alone does not cover two.
    let mut one_amount = both.clone();
    let auth = auth_message(&chain.state.chain_id, &both.txid(), FORM_SPEND, &h, u128::from(FUNDED), &[]);
    one_amount.inputs[0].witness = witness::spend(ALG_SLH_DSA, &slh.public(), &slh.sign(&auth));
    assert!(chain.refused(vec![one_amount]).contains("does not verify"));
    let mut other_key = both.clone();
    chain.spend(&mut other_key, 0, &pair_key(9));
    assert!(chain.refused(vec![other_key]).contains("not the key of the lock"));
    let mut no_witness = both.clone();
    no_witness.inputs[0].witness.clear();
    assert!(chain.refused(vec![no_witness]).contains("empty witness"));
    let mut ed25519 = both.clone();
    chain.legacy(&mut ed25519, 0, &SEED_A);
    assert!(chain.refused(vec![ed25519]).contains("Witness"));
    // One valid half of the pair next to a half that signs another message spends nothing.
    let mut half = both.clone();
    let (good, bad) = (pair.sign(&chain.auth(&both, FORM_SPEND, m, &[])), pair.sign(&[0u8; 32]));
    half.inputs[1].witness = witness::spend(ALG_ED25519_ML_DSA, &pair.public(), &[&good[..64], &bad[64..]].concat());
    assert!(chain.refused(vec![half.clone()]).contains("does not verify"));
    half.inputs[1].witness = witness::spend(ALG_ED25519_ML_DSA, &pair.public(), &[&bad[..64], &good[64..]].concat());
    assert!(chain.refused(vec![half]).contains("does not verify"));

    chain.add(vec![by_slh, by_pair, both]);
    assert!(chain.state.conservation());
    // A spend changes no lock state.
    assert_eq!((chain.state.lock_state(&h), chain.state.lock_state(&m)), (None, None));
}

// A rotation gives the lock its next key from the next block on: in its own block the old key still spends, after
// it only the new one does, and a disconnected block gives the old key back.
#[test]
fn a_rotation_changes_the_key_of_the_lock_from_the_next_block() {
    let mut chain = Chain::new(Some(101));
    // The lock passes from a key of one algorithm to a key of the other.
    let (old, new) = (pair_key(1), Key::Slh([2u8; 48]));
    let lock = old.lock();
    let next = new.commit();
    let fund = chain.fund(&[lock, lock, lock, lock]);
    chain.add(vec![fund.clone()]);

    let mut rotate = tx(&[op(&fund, 0)], &[lock]);
    let auth = chain.auth(&rotate, FORM_ROTATE, lock, &next);
    rotate.inputs[0].witness = witness::rotate(old.alg(), &old.public(), &next, &old.sign(&auth));
    // The commitment is part of what is signed.
    let mut elsewhere = rotate.clone();
    elsewhere.inputs[0].witness = witness::rotate(old.alg(), &old.public(), &[7u8; 32], &old.sign(&auth));
    assert!(chain.refused(vec![elsewhere]).contains("does not verify"));

    let mut by_old = tx(&[op(&fund, 1)], &[lock]);
    chain.spend(&mut by_old, 0, &old);
    let mut by_new = tx(&[op(&fund, 2)], &[lock]);
    chain.spend(&mut by_new, 0, &new);
    assert!(chain.refused(vec![rotate.clone(), by_new.clone()]).contains("not the key of the lock"));
    chain.add(vec![rotate, by_old]);
    assert_eq!(chain.state.lock_state(&lock), Some(LockState::Key(next)));

    let mut late = tx(&[op(&fund, 3)], &[lock]);
    chain.spend(&mut late, 0, &old);
    assert!(chain.refused(vec![late.clone()]).contains("not the key of the lock"));
    chain.add(vec![by_new]);

    chain.undo();
    chain.undo();
    assert_eq!(chain.state.lock_state(&lock), None);
    chain.add(vec![late]);
    assert!(chain.state.conservation());
}

// The life of a type 1 lock: Ed25519 while it is open, closed by its key, a key attached 100 blocks later with
// the proof of its seed, then spent by that key under the same lock data. The state written to bytes holds it.
#[test]
fn a_type_1_lock_is_closed_then_given_a_key_by_the_proof_of_its_seed() {
    let mut chain = Chain::new(Some(101));
    let a = lock_a();
    let fund = chain.fund(&[a, a, a, a, a]);
    chain.add(vec![fund.clone()]);

    // Open: two inputs of the lock, each with its own Ed25519 witness, as before the rule.
    let mut open = tx(&[op(&fund, 0), op(&fund, 1)], &[a]);
    chain.legacy(&mut open, 0, &SEED_A);
    chain.legacy(&mut open, 1, &SEED_A);
    chain.add(vec![open.clone()]);

    assert!(chain.refused(vec![chain.close(op(&fund, 2), &SEED_A, &SEED_B)]).contains("does not verify"));
    let close = chain.close(op(&fund, 2), &SEED_A, &SEED_A);
    chain.add(vec![close.clone()]);
    let closed_at = chain.state.height();
    assert_eq!(chain.state.lock_state(&a), Some(LockState::Closed(closed_at)));

    // Closed: no Ed25519, no second close, and no key before 100 blocks.
    let mut ed25519 = tx(&[op(&fund, 3)], &[a]);
    chain.legacy(&mut ed25519, 0, &SEED_A);
    assert!(chain.refused(vec![ed25519]).contains("no longer takes Ed25519"));
    let again = chain.close(op(&fund, 3), &SEED_A, &SEED_A);
    assert!(chain.refused(vec![again]).contains("only an open type 1 lock"));

    let key = pair_key(1);
    let commit = key.commit();
    // Two inputs of the lock: the proof of the first covers the second.
    let mut attach = tx(&[op(&fund, 3), op(&fund, 4)], &[a]);
    let auth = chain.auth(&attach, FORM_ATTACH, a, &commit);
    let half = key_half(&SEED_A);
    attach.inputs[0].witness = witness::attach(&half, &commit, &prove(&SEED_A, &auth).expect("proof"));
    assert!(attach.encode().len() < crate::tx::MAX_TX_BYTES);
    chain.grow(ATTACH_DELAY - 2);
    assert_eq!(chain.state.height() + 1, closed_at + ATTACH_DELAY - 1);
    assert!(chain.refused(vec![attach.clone()]).contains("100 blocks after the close"));
    chain.grow(1);

    // The proof is for one commitment and one seed.
    let mut other_commit = attach.clone();
    other_commit.inputs[0].witness[33..65].copy_from_slice(&[7u8; 32]);
    assert!(chain.refused(vec![other_commit]).contains("does not verify"));
    let mut other_seed = attach.clone();
    let proof_b = prove(&SEED_B, &auth).expect("proof");
    other_seed.inputs[0].witness = witness::attach(&key_half(&SEED_B), &commit, &proof_b);
    assert!(chain.refused(vec![other_seed]).contains("does not verify"));
    let mut spend_early = tx(&[op(&close, 0)], &[a]);
    chain.spend(&mut spend_early, 0, &key);
    assert!(chain.refused(vec![spend_early.clone()]).contains("not the key of the lock"));

    chain.add(vec![attach.clone()]);
    assert_eq!(chain.state.lock_state(&a), Some(LockState::Key(commit)));

    // The key spends what the lock held before and what it receives after, under the same lock data.
    let mut spend = tx(&[op(&open, 0), op(&attach, 0), op(&close, 0)], &[a]);
    chain.spend(&mut spend, 0, &key);
    let mut ed25519 = tx(&[op(&close, 0)], &[a]);
    chain.legacy(&mut ed25519, 0, &SEED_A);
    assert!(chain.refused(vec![ed25519]).contains("no longer takes Ed25519"));
    chain.add(vec![spend]);
    assert!(chain.state.conservation());

    // The bytes of the state hold the table and what the kept blocks replaced.
    let bytes = chain.state.snapshot();
    let params = || {
        let mut params = demo::demo_params(T0, demo::PROJECT_LOCK);
        params.pq_from = Some(101);
        params
    };
    let mut read = ChainState::from_snapshot(params(), chain.blocks.clone(), &bytes).expect("the state is read back");
    assert!(read.snapshot() == bytes, "what is read is what was written");
    assert_eq!(read.lock_state(&a), Some(LockState::Key(commit)));
    for state in [&mut chain.state, &mut read] {
        state.disconnect_tip().expect("disconnect");
        state.disconnect_tip().expect("disconnect");
        assert_eq!(state.lock_state(&a), Some(LockState::Closed(closed_at)));
    }
}

// While no lock changed its state, the bytes of the state are those of a network without the rule.
#[test]
fn the_state_bytes_are_unchanged_while_no_lock_changed() {
    let (mut with, mut without) = (Chain::new(Some(101)), Chain::new(None));
    let fund = with.fund(&[lock_a()]);
    with.add(vec![fund.clone()]);
    without.add(vec![fund]);
    assert!(with.state.snapshot() == without.state.snapshot());
}
