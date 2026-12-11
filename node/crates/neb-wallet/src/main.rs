//! `neb-wallet` command line: argument parsing and output only. Keys, scanning,
//! selection and signing are in the library.
//!
//! `--wallet` and `--rpc` come before the command. An error prints
//! `neb-wallet: <error>` on stderr and exits with status 1.

use std::path::{Path, PathBuf};

use neb_chain::LockState;
use neb_chain::keys::{ALG_ED25519_ML_DSA, ALG_SLH_DSA};
use neb_chain::tx::{LOCK_KEYED, LOCK_SINGLE};
use neb_wallet::display::{Look, Row};
use neb_wallet::pq::{self, PqKeys, Signer};
use neb_wallet::wallet::WalletKey;
use neb_wallet::{ADDRESS_PREFIX, RpcClient, Wallet, decode_address, decode_recipient, encode_keyed_address};
use neb_wallet::{format_amount, parse_amount, pay_with, scan};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => {}
        Err(e) => {
            eprintln!("neb-wallet: {e}");
            std::process::exit(1);
        }
    }
}

fn usage() -> String {
    "usage: neb-wallet [--wallet FILE] [--rpc URL] COMMAND\n\
     \n\
     commands:\n\
       new                 create a wallet with one new key, encrypted with a password\n\
       encrypt             encrypt a plain wallet file with a password\n\
       import SECRET       add a 64-hex secret to the wallet\n\
       list                print the addresses\n\
       address             print the first address\n\
       lock                print the lock of the first key, for neb-node --miner-lock\n\
       lock-of ADDRESS     print the lock of a neb1 address, for neb-node --miner-lock\n\
       public-key          print the Ed25519 public key of the first key (64 hex)\n\
       balance             scan the node and print the balance\n\
       send ADDRESS AMOUNT send coins to a neb1 address; more ADDRESS AMOUNT pairs pay\n\
                           several addresses with one transaction\n\
     \n\
     on a network with key locks:\n\
       pq-address [slh-dsa] print the address of the first key that an Ed25519 signature and\n\
                           an ML-DSA-65 signature spend together, or with slh-dsa the one\n\
                           that an SLH-DSA signature spends\n\
       close               close the first address to Ed25519 signatures; a key is attached\n\
                           to it 100 blocks later, and nothing leaves it in between\n\
       attach [slh-dsa]    give the closed address its Ed25519 and ML-DSA-65 key pair, or\n\
                           its SLH-DSA key\n\
                           once --key-on-this-network-only is added: an attach publishes the\n\
                           Ed25519 signing key of the address, so never attach a key that\n\
                           holds coins on another network\n\
     \n\
     defaults: --wallet wallet.txt --rpc http://127.0.0.1:8432\n\
     The password is asked on the terminal, or read from NEB_WALLET_PASSWORD."
        .to_string()
}

const PASSWORD_ENV: &str = "NEB_WALLET_PASSWORD";
/// What `attach` asks for before it publishes the signing scalar of a key.
const CONFIRM_ATTACH: &str = "--key-on-this-network-only";

/// Opens the wallet file, asking for the password when the file is encrypted.
fn open(path: &Path) -> Result<Wallet, String> {
    if !Wallet::is_encrypted(path).map_err(|e| e.to_string())? {
        return Wallet::load(path).map_err(|e| e.to_string());
    }
    let password = match std::env::var(PASSWORD_ENV) {
        Ok(p) => p,
        Err(_) => rpassword::prompt_password("wallet password: ").map_err(|e| format!("password: {e}"))?,
    };
    Wallet::load_with_password(path, &password).map_err(|e| e.to_string())
}

/// A new password, typed twice. Empty means no encryption when `allow_empty`.
fn new_password(allow_empty: bool) -> Result<Option<String>, String> {
    let password = match std::env::var(PASSWORD_ENV) {
        Ok(p) => p,
        Err(_) => {
            let hint = if allow_empty { " (empty: no encryption)" } else { "" };
            let first = rpassword::prompt_password(format!("new wallet password{hint}: "))
                .map_err(|e| format!("password: {e}"))?;
            let again = rpassword::prompt_password("again: ").map_err(|e| format!("password: {e}"))?;
            if first != again {
                return Err("the two passwords differ".into());
            }
            first
        }
    };
    match (password.is_empty(), allow_empty) {
        (false, _) => Ok(Some(password)),
        (true, true) => Ok(None),
        (true, false) => Err("the password is empty".into()),
    }
}

fn run(args: &[String]) -> Result<(), String> {
    let mut wallet_path = PathBuf::from("wallet.txt");
    let mut rpc_url = "http://127.0.0.1:8432".to_string();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--wallet" => {
                wallet_path = PathBuf::from(args.get(i + 1).ok_or("--wallet needs a value")?);
                i += 2;
            }
            "--rpc" => {
                rpc_url = args.get(i + 1).ok_or("--rpc needs a value")?.clone();
                i += 2;
            }
            "--help" | "-h" => {
                println!("{}", usage());
                return Ok(());
            }
            _ => break,
        }
    }
    let command = args.get(i).map(String::as_str).unwrap_or("");
    match command {
        "new" => {
            let wallet = match new_password(true)? {
                Some(password) => Wallet::create_encrypted(&wallet_path, &password),
                None => Wallet::create(&wallet_path),
            }
            .map_err(|e| e.to_string())?;
            let addresses: Vec<String> = wallet.keys.iter().map(|k| k.address.clone()).collect();
            print!("{}", Look::detect().created(&wallet.path, &addresses));
            Ok(())
        }
        "encrypt" => {
            if Wallet::is_encrypted(&wallet_path).map_err(|e| e.to_string())? {
                return Err("the wallet is already encrypted".into());
            }
            let mut wallet = Wallet::load(&wallet_path).map_err(|e| e.to_string())?;
            let password = new_password(false)?.expect("a password");
            wallet.encrypt(&password).map_err(|e| e.to_string())?;
            println!("encrypted {}", wallet.path);
            Ok(())
        }
        "import" => {
            let secret = args.get(i + 1).ok_or("import needs a 64-hex secret")?;
            let key = WalletKey::from_text(secret).map_err(|e| e.to_string())?;
            let mut wallet = if wallet_path.exists() {
                open(&wallet_path)?
            } else {
                Wallet::empty(wallet_path.display().to_string())
            };
            if wallet.key_for_lock(&key.lock_data).is_none() {
                wallet.keys.push(key);
                wallet.save().map_err(|e| e.to_string())?;
            }
            println!("address {}", wallet.keys.last().expect("one key").address);
            Ok(())
        }
        "list" => {
            let wallet = open(&wallet_path)?;
            for key in &wallet.keys {
                println!("{}", key.address);
            }
            Ok(())
        }
        "address" => {
            let wallet = open(&wallet_path)?;
            let key = wallet.keys.first().ok_or("wallet has no keys")?;
            println!("{}", key.address);
            Ok(())
        }
        "lock" => {
            let wallet = open(&wallet_path)?;
            let key = wallet.keys.first().ok_or("wallet has no keys")?;
            println!("{}", key.lock_hex());
            Ok(())
        }
        "public-key" => {
            let wallet = open(&wallet_path)?;
            let key = wallet.keys.first().ok_or("wallet has no keys")?;
            println!("{}", key.public_hex());
            Ok(())
        }
        "lock-of" => {
            let address = args.get(i + 1).ok_or("lock-of needs an address")?;
            let lock = decode_address(ADDRESS_PREFIX, address).map_err(|e| e.to_string())?;
            println!("{}", lock.iter().map(|b| format!("{b:02x}")).collect::<String>());
            Ok(())
        }
        "pq-address" => {
            let wallet = open(&wallet_path)?;
            let key = wallet.keys.first().ok_or("wallet has no keys")?;
            let keys = PqKeys::of(&key.secret, &chain_id(&RpcClient::new(rpc_url.clone())?)?);
            let lock = match args.get(i + 1).map(String::as_str) {
                None => keys.pair_lock,
                Some("slh-dsa") => keys.slh_dsa_lock,
                Some(other) => return Err(format!("unknown kind of address {other}")),
            };
            println!("{}", encode_keyed_address(ADDRESS_PREFIX, &lock));
            Ok(())
        }
        "close" | "attach" => {
            let rest: Vec<&str> = args[i + 1..].iter().map(String::as_str).collect();
            let (alg, confirmed) = match (command, &rest[..]) {
                (_, []) => (ALG_ED25519_ML_DSA, false),
                ("attach", ["slh-dsa"]) => (ALG_SLH_DSA, false),
                ("attach", [CONFIRM_ATTACH]) => (ALG_ED25519_ML_DSA, true),
                ("attach", ["slh-dsa", CONFIRM_ATTACH]) => (ALG_SLH_DSA, true),
                (_, [other, ..]) => return Err(format!("unknown argument {other}")),
            };
            // An attach publishes the signing scalar of the Ed25519 key (spec/pq-locks.md section 6.2): safe on
            // the network where the address is closed, and nowhere else.
            if command == "attach" && !confirmed {
                return Err(format!(
                    "attach publishes the Ed25519 signing key of this address. The address is closed on this network, so nothing can be taken from it here. On any other network where the same key holds coins, anyone could then spend them. If this key is used on this network only, run the command again with {CONFIRM_ATTACH}"
                ));
            }
            let wallet = open(&wallet_path)?;
            let key = wallet.keys.first().ok_or("wallet has no keys")?;
            let client = RpcClient::new(rpc_url.clone())?;
            let chain_id = chain_id(&client)?;
            let scan = scan(&client, &wallet).map_err(|e| e.to_string())?;
            let next = scan.tip_height + 1;
            let lock = (LOCK_SINGLE, key.lock_data);
            // the largest output of the address pays the fee and goes back to the address
            let utxo = scan
                .utxos
                .iter()
                .filter(|u| (u.lock_type, u.lock_data) == lock && u.mature(next))
                .max_by_key(|u| u.amount)
                .ok_or("the address holds no output to spend")?;
            let state = pq::lock_state(&client, &lock).map_err(|e| e.to_string())?;
            let tx = match (command, state) {
                ("close", None) => pq::close(key, utxo, &chain_id),
                ("close", Some(_)) => return Err("the address is already closed".into()),
                ("attach", Some(LockState::Closed(at))) if next >= at + 100 => {
                    pq::attach(key, utxo, &chain_id, &PqKeys::of(&key.secret, &chain_id).commit(alg))
                }
                ("attach", Some(LockState::Closed(at))) => {
                    return Err(format!(
                        "the address was closed in block {at}: a key is attached from block {}",
                        at + 100
                    ));
                }
                ("attach", None) => return Err("the address is open: run `close` first".into()),
                _ => return Err("the address already has a key".into()),
            }
            .map_err(|e| e.to_string())?;
            let txid = client.send_raw_transaction(&hex(&tx.encode()))?;
            println!("address  {}", key.address);
            println!("fee      {} NEB", format_amount(utxo.amount - tx.outputs[0].amount));
            println!("txid     {txid}");
            Ok(())
        }
        "balance" => {
            let wallet = open(&wallet_path)?;
            let client = neb_wallet::RpcClient::new(rpc_url.clone())?;
            let scan = scan(&client, &wallet).map_err(|e| e.to_string())?;
            let next = scan.tip_height + 1;
            let mut rows = Vec::new();
            // the type 3 addresses of a key are listed when they hold something
            let chain_id = chain_id(&client)?;
            for keys in wallet.keys.iter().map(|k| PqKeys::of(&k.secret, &chain_id)) {
                for lock in [keys.pair_lock, keys.slh_dsa_lock] {
                    let held: u64 = scan
                        .utxos
                        .iter()
                        .filter(|u| (u.lock_type, u.lock_data) == (LOCK_KEYED, lock))
                        .map(|u| u.amount)
                        .sum();
                    if held > 0 {
                        let address = encode_keyed_address(ADDRESS_PREFIX, &lock);
                        rows.push(Row { address, confirmed: format_amount(held), immature: None });
                    }
                }
            }
            for key in &wallet.keys {
                let confirmed: u64 = scan
                    .utxos
                    .iter()
                    .filter(|u| key.controls(u.lock_type, &u.lock_data) && u.mature(next))
                    .map(|u| u.amount)
                    .sum();
                // coinbase outputs younger than 100 blocks (spec/node.md section 5.3)
                let pending: u64 = scan
                    .utxos
                    .iter()
                    .filter(|u| key.controls(u.lock_type, &u.lock_data) && !u.mature(next))
                    .map(|u| u.amount)
                    .sum();
                rows.push(Row {
                    address: key.address.clone(),
                    confirmed: format_amount(confirmed),
                    immature: (pending > 0).then(|| format_amount(pending)),
                });
            }
            print!("{}", Look::detect().balance(scan.tip_height, &rows, &format_amount(scan.mature_balance())));
            Ok(())
        }
        "send" => {
            // one or several pairs: ADDRESS AMOUNT [ADDRESS AMOUNT ...], all paid by one transaction
            let pairs = &args[(i + 1).min(args.len())..];
            if pairs.is_empty() || !pairs.len().is_multiple_of(2) {
                return Err("send needs an address and an amount for each recipient".into());
            }
            let mut payments = Vec::with_capacity(pairs.len() / 2);
            for pair in pairs.chunks(2) {
                let lock = decode_recipient(ADDRESS_PREFIX, &pair[0]).map_err(|e| format!("{}: {e}", pair[0]))?;
                let amount = parse_amount(&pair[1]).map_err(|e| format!("{}: {e}", pair[1]))?;
                payments.push((lock, amount));
            }
            let wallet = open(&wallet_path)?;
            let change = wallet.keys.first().ok_or("wallet has no keys")?.lock_data;
            let client = neb_wallet::RpcClient::new(rpc_url.clone())?;
            let scan = scan(&client, &wallet).map_err(|e| e.to_string())?;
            // The scan reads blocks only, not the mempool: an output spent by a
            // pending transaction can be selected again, and the node refuses a
            // payment that spends it a second time.
            let chain_id = chain_id(&client)?;
            // An output of an address that is closed and has no key yet cannot be spent.
            let signer =
                Signer::new(&wallet, &client, chain_id, scan.tip_height + 1, &scan.utxos).map_err(|e| e.to_string())?;
            let utxos: Vec<_> = scan.mature().into_iter().filter(|u| signer.spendable(u)).collect();
            let (tx, selection) =
                pay_with(&wallet, &utxos, &payments, &chain_id, change, Some(&signer)).map_err(|e| e.to_string())?;
            let txid = client.send_raw_transaction(&hex(&tx.encode()))?;
            println!("outputs  {}", payments.len());
            println!("inputs   {}", selection.inputs.len());
            println!("change   {} NEB", format_amount(selection.change));
            println!("fee      {} NEB", format_amount(selection.fee));
            println!("txid     {txid}");
            Ok(())
        }
        "" => {
            println!("{}", usage());
            Ok(())
        }
        other => Err(format!("unknown command {other}")),
    }
}

/// The chain id: the genesis block id (spec/node.md section 5.2).
fn chain_id(client: &RpcClient) -> Result<[u8; 32], String> {
    decode_hex32(&client.block_hash(0)?).ok_or_else(|| "bad genesis hash".to_string())
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn decode_hex32(text: &str) -> Option<[u8; 32]> {
    if text.len() != 64 {
        return None;
    }
    let mut out = [0u8; 32];
    for i in 0..32 {
        out[i] = u8::from_str_radix(&text[2 * i..2 * i + 2], 16).ok()?;
    }
    Some(out)
}
