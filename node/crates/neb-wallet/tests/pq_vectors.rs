//! The vectors of spec/pq-locks.md. `vectors/pq-locks.txt` is rebuilt here line by line and compared with the file,
//! and `pow/oracle/pq_locks_oracle.py`, written from the specification only, replays the same file.
//!
//! `NEB_WRITE_VECTORS=1 cargo test -p neb-wallet --test pq_vectors` writes the file again after a change of the
//! specification.

use std::fmt::Write as _;

use neb_chain::auth::{FORM_ATTACH, FORM_CLOSE, FORM_ROTATE, FORM_SPEND, auth_message};
use neb_chain::keys::{self, ALG_ED25519_ML_DSA, ALG_SLH_DSA};
use neb_chain::tx::{LOCK_KEYED, LOCK_SINGLE};
use neb_wallet::encode_keyed_address;

fn hex(bytes: &[u8]) -> String {
    bytes.iter().fold(String::new(), |mut s, b| {
        let _ = write!(s, "{b:02x}");
        s
    })
}

/// 32 bytes that depend on `label` only.
fn bytes_of(label: &str) -> [u8; 32] {
    *blake3::hash(format!("neb-pq-vectors {label}").as_bytes()).as_bytes()
}

fn signature_line(out: &mut String, alg: u8, public: &[u8], msg: &[u8; 32], sig: &[u8]) {
    let valid = keys::verify(alg, public, msg, sig);
    let _ = writeln!(out, "sig {alg} {} {} {} {}", hex(public), hex(msg), hex(sig), u8::from(valid));
}

fn seed48(label: &str) -> [u8; 48] {
    let mut seed = [0u8; 48];
    seed[..32].copy_from_slice(&bytes_of(label));
    seed[32..].copy_from_slice(&bytes_of(&format!("{label}, public seed"))[..16]);
    seed
}

fn build() -> String {
    let mut out = String::from("neb-pq-lock-vectors 2\n");
    let slh_seed = seed48("slh-dsa seed 0");
    let slh = keys::slh_dsa_public(&slh_seed);
    let (ed_seed, ml_seed) = (bytes_of("ed25519 seed 0"), bytes_of("ml-dsa seed 0"));
    let pair = keys::pair_public(&ed_seed, &ml_seed);
    let other_pair = keys::pair_public(&bytes_of("ed25519 seed 1"), &bytes_of("ml-dsa seed 1"));

    // commit(alg, public key) of section 2, and the address of the type 3 lock it gives (section 8)
    for (alg, public) in
        [(ALG_SLH_DSA, &slh[..]), (ALG_ED25519_ML_DSA, &pair[..]), (ALG_ED25519_ML_DSA, &other_pair[..])]
    {
        let commit = keys::commit(alg, public);
        let _ = writeln!(out, "commit {alg} {} {}", hex(public), hex(&commit));
        let _ = writeln!(out, "address {} {}", hex(&commit), encode_keyed_address("neb", &commit));
    }

    // auth of section 5: every form, both lock types, with and without the commitment the form carries
    let (chain_id, txid, lock, extra) = (bytes_of("chain"), bytes_of("txid"), bytes_of("lock"), bytes_of("extra"));
    let cases: [(u8, u8, u128, bool); 5] = [
        (FORM_CLOSE, LOCK_SINGLE, 1, false),
        (FORM_ATTACH, LOCK_SINGLE, 2_000_000_000, true),
        (FORM_SPEND, LOCK_KEYED, 123_456_789, false),
        (FORM_SPEND, LOCK_SINGLE, u128::from(u64::MAX) + 5, false),
        (FORM_ROTATE, LOCK_KEYED, 7, true),
    ];
    for (form, lock_type, total, with_extra) in cases {
        let carried: &[u8] = if with_extra { &extra } else { &[] };
        let auth = auth_message(&chain_id, &txid, form, &(lock_type, lock), total, carried);
        let shown = if with_extra { hex(&extra) } else { "-".to_string() };
        let _ = writeln!(
            out,
            "auth {} {} {form} {lock_type} {} {total} {shown} {}",
            hex(&chain_id),
            hex(&txid),
            hex(&lock),
            hex(&auth)
        );
    }

    // signatures of sections 3 and 4: each algorithm, then what verification must refuse
    let msg = bytes_of("message 0");
    let flipped = |bytes: &[u8], at: usize| {
        let mut s = bytes.to_vec();
        s[at] ^= 1;
        s
    };
    let good = keys::slh_dsa_sign(&slh_seed, &msg).expect("an SLH-DSA signature");
    signature_line(&mut out, ALG_SLH_DSA, &slh, &msg, &good);
    signature_line(&mut out, ALG_SLH_DSA, &slh, &msg, &flipped(&good, 40));
    signature_line(&mut out, ALG_SLH_DSA, &slh, &msg, &good[..good.len() - 1]);
    signature_line(&mut out, ALG_SLH_DSA, &slh, &bytes_of("message 1"), &good);

    let good = keys::pair_sign(&ed_seed, &ml_seed, &msg).expect("a signature of the pair");
    let other = keys::pair_sign(&bytes_of("ed25519 seed 1"), &ml_seed, &msg).expect("a signature of the pair");
    signature_line(&mut out, ALG_ED25519_ML_DSA, &pair, &msg, &good);
    // each half alone is not enough: a changed Ed25519 half, a changed ML-DSA-65 half, the Ed25519 half of another key
    signature_line(&mut out, ALG_ED25519_ML_DSA, &pair, &msg, &flipped(&good, 3));
    signature_line(&mut out, ALG_ED25519_ML_DSA, &pair, &msg, &flipped(&good, 100));
    signature_line(&mut out, ALG_ED25519_ML_DSA, &pair, &msg, &[&other[..64], &good[64..]].concat());
    signature_line(&mut out, ALG_ED25519_ML_DSA, &pair, &msg, &good[64..]);
    signature_line(&mut out, ALG_ED25519_ML_DSA, &pair, &msg, &[&good[..], &[0u8][..]].concat());
    signature_line(&mut out, ALG_ED25519_ML_DSA, &pair, &bytes_of("message 1"), &good);
    signature_line(&mut out, ALG_ED25519_ML_DSA, &other_pair, &msg, &good);
    out
}

#[test]
fn the_vectors_of_the_key_locks_are_those_of_the_file() {
    let path = format!("{}/../../../vectors/pq-locks.txt", env!("CARGO_MANIFEST_DIR"));
    let built = build();
    if std::env::var_os("NEB_WRITE_VECTORS").is_some() {
        std::fs::write(&path, &built).expect("vectors/pq-locks.txt is written");
    }
    let file = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("cannot read {path}: {e}"));
    assert_eq!(file.replace("\r\n", "\n"), built, "vectors/pq-locks.txt differs from what the code computes");

    // the file holds what it claims: one valid signature per algorithm, of its length, and every other one refused
    let verdicts: Vec<(usize, bool)> = built
        .lines()
        .filter_map(|l| l.strip_prefix("sig "))
        .map(|l| {
            let f: Vec<&str> = l.split(' ').collect();
            (f[3].len() / 2, f[4] == "1")
        })
        .collect();
    let valid: Vec<usize> = verdicts.iter().filter(|v| v.1).map(|v| v.0).collect();
    assert_eq!(valid, [7856, 3373]);
    assert_eq!(verdicts.iter().filter(|v| !v.1).count(), 10);
}
