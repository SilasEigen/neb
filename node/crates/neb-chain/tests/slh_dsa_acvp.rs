//! SLH-DSA-SHA2-128s against the ACVP vectors of NIST for FIPS 205. `vectors/slh-dsa-sha2-128s-acvp.txt` holds the
//! SLH-DSA-SHA2-128s cases of the files `SLH-DSA-keyGen-FIPS205`, `SLH-DSA-sigGen-FIPS205` and
//! `SLH-DSA-sigVer-FIPS205` of the repository usnistgov/ACVP-Server (`gen-val/json-files`,
//! `internalProjection.json`): every key generation, and the signatures of the external interface without
//! pre-hash, the one of spec/pq-locks.md section 3. Signing is compared on the deterministic cases.

use neb_chain::keys;
use slh_dsa::{Sha2_128s, Signature, SigningKey, VerifyingKey};

fn bytes(hex: &str) -> Vec<u8> {
    if hex == "-" {
        return Vec::new();
    }
    assert_eq!(hex.len() % 2, 0);
    (0..hex.len()).step_by(2).map(|i| u8::from_str_radix(&hex[i..i + 2], 16).expect("hex")).collect()
}

#[test]
fn slh_dsa_sha2_128s_agrees_with_the_acvp_vectors() {
    let path = format!("{}/../../../vectors/slh-dsa-sha2-128s-acvp.txt", env!("CARGO_MANIFEST_DIR"));
    let file = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("cannot read {path}: {e}"));
    let mut lines = file.lines();
    assert_eq!(lines.next(), Some("slh-dsa-sha2-128s-acvp 1"));
    let (mut keygen, mut siggen, mut accepted, mut refused) = (0, 0, 0, 0);
    for (number, line) in lines.enumerate() {
        let f: Vec<&str> = line.split(' ').collect();
        match f[..] {
            ["keygen", sk_seed, sk_prf, pk_seed, public] => {
                let seed: [u8; 48] = [bytes(sk_seed), bytes(sk_prf), bytes(pk_seed)].concat().try_into().expect("48");
                assert_eq!(keys::slh_dsa_public(&seed).to_vec(), bytes(public), "line {}", number + 2);
                keygen += 1;
            }
            ["siggen", secret, msg, ctx, sig] => {
                let key = SigningKey::<Sha2_128s>::try_from(&bytes(secret)[..]).expect("a 64-byte key");
                let got = key.try_sign_with_context(&bytes(msg), &bytes(ctx), None).expect("a context of 255 bytes");
                assert_eq!(got.to_vec(), bytes(sig), "line {}", number + 2);
                siggen += 1;
            }
            ["sigver", public, msg, ctx, sig, verdict] => {
                let key = VerifyingKey::<Sha2_128s>::try_from(&bytes(public)[..]).expect("a 32-byte key");
                let valid = Signature::<Sha2_128s>::try_from(&bytes(sig)[..])
                    .is_ok_and(|sig| key.try_verify_with_context(&bytes(msg), &bytes(ctx), &sig).is_ok());
                assert_eq!(valid, verdict == "1", "line {}", number + 2);
                if valid { accepted += 1 } else { refused += 1 }
            }
            _ => panic!("line {}: unknown line", number + 2),
        }
    }
    // the file is whole: a truncated copy would pass the loop above
    assert_eq!((keygen, siggen, accepted, refused), (10, 7, 2, 12));
}
