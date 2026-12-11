//! End-to-end tests of the keys of the wallet for key locks (spec/pq-locks.md) against a real node and its
//! JSON-RPC server. The rule starts at block 1 and `verify_pow` is false, so blocks need no ticket search.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use neb_chain::keys::{self, ALG_ED25519_ML_DSA, ALG_SLH_DSA};
use neb_chain::state::{project_share, subsidy};
use neb_chain::tx::{LOCK_KEYED, LOCK_SINGLE, Transaction};
use neb_chain::{Lock, LockState, demo};
use neb_node::params::NetworkParams;
use neb_node::rpc::RpcHandle;
use neb_node::{Node, NodeConfig};
use neb_wallet::pq::{self, PqKeys, Signer};
use neb_wallet::{OwnedUtxo, RpcClient, Wallet, WalletError, encode_keyed_address, pay_with, scan};

const T0: u32 = 1_700_000_000;
const COIN: u64 = 100_000_000;
/// A lock of someone else.
const OTHER: Lock = (LOCK_SINGLE, [0x33; 32]);
static SEQ: AtomicU64 = AtomicU64::new(0);

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

struct Net {
    node: Node,
    _rpc: RpcHandle,
    client: RpcClient,
    dir: PathBuf,
    chain_id: [u8; 32],
}

impl Net {
    /// A node whose genesis pays the first key of a new wallet file, 101 blocks later: that output is mature.
    fn start(tag: &str) -> (Net, Wallet) {
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("neb-wallet-pq-e2e-{tag}-{}-{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let wallet = Wallet::create(dir.join("wallet.txt")).expect("wallet");
        let mut chain = demo::demo_params(T0, demo::PROJECT_LOCK);
        chain.pq_from = Some(1);
        let network = NetworkParams {
            name: "test",
            magic: [9, 9, 9, 9],
            p2p_port: 0,
            work_port: 0,
            rpc_port: 0,
            address_prefix: "neb",
            protocol_version: 1,
            max_peers: 8,
            user_agent: "neb-test",
            dataset_names: &[],
            genesis: demo::genesis_to(T0, wallet.keys[0].lock_data),
            chain,
        };
        let node = Node::open(NodeConfig { network, data_dir: dir.join("node"), verify_pow: false }).expect("node");
        let rpc = node.start_rpc("127.0.0.1:0".parse().unwrap()).expect("rpc");
        let client = RpcClient::new(format!("http://{}", rpc.addr)).expect("client");
        let chain_id = node.chain_id();
        let mut net = Net { node, _rpc: rpc, client, dir, chain_id };
        net.mine(101, Vec::new());
        (net, wallet)
    }

    /// Connects `count` blocks; the first holds `txs`.
    fn mine(&mut self, count: u32, mut txs: Vec<Transaction>) {
        for _ in 0..count {
            let height = self.node.height() + 1;
            let reward = subsidy(height);
            let mut all =
                vec![demo::coinbase(height, demo::MINER_LOCK, demo::PROJECT_LOCK, reward - project_share(reward))];
            all.append(&mut txs);
            let block = demo::block(self.node.tip_id(), T0 + 60 * height, 0xC280_0000, 5000 + height, all);
            self.node.accept_block(block).expect("connect");
        }
    }

    /// Hands `tx` to the node, then puts it in a block.
    fn confirm(&mut self, tx: &Transaction) {
        self.client.send_raw_transaction(&hex(&tx.encode())).expect("the node takes the transaction");
        self.mine(1, vec![tx.clone()]);
    }

    /// The payment of `amount` to `to` from the outputs of `wallet` that `from` keeps.
    fn payment(
        &self,
        wallet: &Wallet,
        from: impl Fn(&OwnedUtxo) -> bool,
        to: Lock,
        amount: u64,
    ) -> Result<Transaction, WalletError> {
        let scan = scan(&self.client, wallet)?;
        let next = scan.tip_height + 1;
        let signer = Signer::new(wallet, &self.client, self.chain_id, next, &scan.utxos)?;
        let utxos: Vec<OwnedUtxo> = scan.mature().into_iter().filter(|u| signer.spendable(u) && from(u)).collect();
        let change = wallet.keys[0].lock_data;
        pay_with(wallet, &utxos, &[(to, amount)], &self.chain_id, change, Some(&signer)).map(|(tx, _)| tx)
    }

    /// Makes `payment` and confirms it.
    fn pay(&mut self, wallet: &Wallet, from: impl Fn(&OwnedUtxo) -> bool, to: Lock, amount: u64) -> Transaction {
        let tx = self.payment(wallet, from, to, amount).expect("payment");
        self.confirm(&tx);
        tx
    }

    fn held(&self, wallet: &Wallet, lock: Lock) -> u64 {
        let scan = scan(&self.client, wallet).expect("scan");
        scan.utxos.iter().filter(|u| (u.lock_type, u.lock_data) == lock).map(|u| u.amount).sum()
    }

    fn state(&self, lock: &Lock) -> Option<LockState> {
        pq::lock_state(&self.client, lock).expect("getlock")
    }

    fn stop(self) {
        let dir = self.dir.clone();
        drop(self);
        let _ = std::fs::remove_dir_all(dir);
    }
}

// The two type 3 addresses of a key receive and pay, and a copy of the wallet made from its secret alone pays from
// them too: the keys keep no count of their signatures.
#[test]
fn a_wallet_pays_from_its_type_3_addresses_and_so_does_a_restored_copy() {
    let (mut net, wallet) = Net::start("type3");
    let keys = PqKeys::of(&wallet.keys[0].secret, &net.chain_id);
    let (p, s): (Lock, Lock) = ((LOCK_KEYED, keys.pair_lock), (LOCK_KEYED, keys.slh_dsa_lock));

    // Three outputs at each address: each payment below spends one, and its change goes to the type 1 address.
    for _ in 0..3 {
        net.pay(&wallet, |u| u.lock_type == LOCK_SINGLE, p, 2 * COIN);
        net.pay(&wallet, |u| u.lock_type == LOCK_SINGLE, s, 2 * COIN);
    }
    assert_eq!((net.held(&wallet, p), net.held(&wallet, s)), (6 * COIN, 6 * COIN));
    // A type 3 lock that never changed its key has no entry: its key is its lock data.
    assert_eq!(net.state(&p), Some(LockState::Key(p.1)));

    // One input and two outputs: the sizes of spec/pq-locks.md section 9.
    let by_pair = net.pay(&wallet, |u| u.lock_data == p.1, OTHER, COIN);
    assert_eq!(by_pair.encode().len(), 5483);
    assert_eq!(p.1, keys::commit(ALG_ED25519_ML_DSA, &by_pair.inputs[0].witness[2..1986]));
    let by_slh_dsa = net.pay(&wallet, |u| u.lock_data == s.1, OTHER, COIN);
    assert_eq!(by_slh_dsa.encode().len(), 8014);
    assert_eq!(s.1, keys::commit(ALG_SLH_DSA, &by_slh_dsa.inputs[0].witness[2..34]));

    // The same secret in another file pays from both addresses, again and again.
    let restored_path = net.dir.join("restored.txt");
    std::fs::write(&restored_path, format!("{}\n", wallet.keys[0].secret_hex())).unwrap();
    let restored = Wallet::load(&restored_path).unwrap();
    for _ in 0..2 {
        net.pay(&restored, |u| u.lock_data == p.1, OTHER, COIN);
        net.pay(&restored, |u| u.lock_data == s.1, OTHER, COIN);
    }
    assert_eq!((net.held(&wallet, p), net.held(&wallet, s)), (0, 0));

    // The command line prints the two addresses and pays one of them.
    let run = |args: &[&str]| {
        let url = format!("http://{}", net._rpc.addr);
        let out = std::process::Command::new(env!("CARGO_BIN_EXE_neb-wallet"))
            .args(["--wallet", &wallet.path, "--rpc", &url])
            .args(args)
            .output()
            .expect("neb-wallet runs");
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        String::from_utf8(out.stdout).unwrap()
    };
    let address = run(&["pq-address"]);
    assert_eq!(address.trim(), encode_keyed_address("neb", &p.1));
    let slh_dsa_address = run(&["pq-address", "slh-dsa"]);
    assert_eq!(slh_dsa_address.trim(), encode_keyed_address("neb", &s.1));
    let sent = run(&["send", slh_dsa_address.trim(), "0.5"]);
    let txid = sent.lines().find_map(|l| l.strip_prefix("txid")).expect("a txid").trim().to_string();
    let txid: Vec<u8> = (0..32).map(|i| u8::from_str_radix(&txid[2 * i..2 * i + 2], 16).unwrap()).collect();
    assert!(net.node.has_tx(&txid.try_into().unwrap()));
    net.stop();
}

// The Ed25519 address of a wallet is closed, given a key 100 blocks later with the proof of its seed, and pays
// again under the same address: by its Ed25519 and ML-DSA-65 key pair, or by its SLH-DSA key.
#[test]
fn a_wallet_closes_its_address_attaches_a_key_and_pays_with_it() {
    for alg in [ALG_ED25519_ML_DSA, ALG_SLH_DSA] {
        let (mut net, wallet) = Net::start("attach");
        let key = &wallet.keys[0];
        let a: Lock = (LOCK_SINGLE, key.lock_data);
        let largest = |net: &Net| {
            let scan = scan(&net.client, &wallet).expect("scan");
            scan.utxos.into_iter().filter(|u| (u.lock_type, u.lock_data) == a).max_by_key(|u| u.amount).unwrap()
        };
        // Two outputs at the address.
        net.pay(&wallet, |_| true, a, 5 * COIN);

        let close = pq::close(key, &largest(&net), &net.chain_id).unwrap();
        net.confirm(&close);
        let closed_at = net.node.height();
        assert_eq!(net.state(&a), Some(LockState::Closed(closed_at)));
        // Nothing leaves a closed address.
        assert!(net.payment(&wallet, |_| true, OTHER, COIN).is_err());

        let commit = PqKeys::of(&key.secret, &net.chain_id).commit(alg);
        net.mine(98, Vec::new());
        let attach = pq::attach(key, &largest(&net), &net.chain_id, &commit).unwrap();
        let early = net.client.send_raw_transaction(&hex(&attach.encode())).expect_err("one block too early");
        assert!(early.contains("100 blocks after the close"), "{early}");
        net.mine(1, Vec::new());
        net.confirm(&attach);
        assert_eq!(net.state(&a), Some(LockState::Key(commit)));

        // Both outputs of the address in one payment: one signature, and the second input has no witness.
        let before = net.held(&wallet, a);
        let tx = net.pay(&wallet, |_| true, OTHER, 15 * COIN);
        assert_eq!((tx.inputs.len(), tx.inputs[1].witness.len()), (2, 0));
        assert_eq!(tx.inputs[0].witness.len(), if alg == ALG_SLH_DSA { 7890 } else { 5359 });
        // The change came back to the same address.
        assert_eq!(tx.outputs[1].lock_data, a.1);
        assert!(net.held(&wallet, a) == tx.outputs[1].amount && before > 15 * COIN);
        net.stop();
    }
}
