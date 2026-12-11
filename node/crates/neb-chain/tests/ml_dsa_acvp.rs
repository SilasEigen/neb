//! ML-DSA-65 against the ACVP vectors of NIST for FIPS 204. `vectors/ml-dsa-65-acvp.txt` holds the ML-DSA-65 cases
//! of the files `ML-DSA-keyGen-FIPS204`, `ML-DSA-sigGen-FIPS204` and `ML-DSA-sigVer-FIPS204` of the repository
//! usnistgov/ACVP-Server (`gen-val/json-files`, `internalProjection.json`): every key generation, and the
//! signatures of the external interface without pre-hash, the one of spec/pq-locks.md section 4. Signing is
//! compared on the deterministic cases.

use ml_dsa::{EncodedVerifyingKey, ExpandedSigningKey, MlDsa65, Signature, VerifyingKey};
use neb_chain::keys;

fn bytes(hex: &str) -> Vec<u8> {
    if hex == "-" {
        return Vec::new();
    }
    assert_eq!(hex.len() % 2, 0);
    (0..hex.len()).step_by(2).map(|i| u8::from_str_radix(&hex[i..i + 2], 16).expect("hex")).collect()
}

#[test]
fn ml_dsa_65_agrees_with_the_acvp_vectors() {
    let path = format!("{}/../../../vectors/ml-dsa-65-acvp.txt", env!("CARGO_MANIFEST_DIR"));
    let file = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("cannot read {path}: {e}"));
    let mut lines = file.lines();
    assert_eq!(lines.next(), Some("ml-dsa-65-acvp 1"));
    let (mut keygen, mut siggen, mut accepted, mut refused) = (0, 0, 0, 0);
    for (number, line) in lines.enumerate() {
        let f: Vec<&str> = line.split(' ').collect();
        match f[..] {
            ["keygen", seed, public] => {
                let seed: [u8; 32] = bytes(seed).try_into().expect("a seed is 32 bytes");
                assert_eq!(keys::ml_dsa_public(&seed), bytes(public), "line {}", number + 2);
                keygen += 1;
            }
            ["siggen", secret, msg, ctx, sig] => {
                let secret = bytes(secret);
                // the vectors give the expanded key, not its seed
                #[allow(deprecated)]
                let key =
                    ExpandedSigningKey::<MlDsa65>::from_expanded(secret[..].try_into().expect("a 4,032-byte key"));
                let got = key.sign_deterministic(&bytes(msg), &bytes(ctx)).expect("a context of 255 bytes at most");
                assert_eq!(got.encode().to_vec(), bytes(sig), "line {}", number + 2);
                siggen += 1;
            }
            ["sigver", public, msg, ctx, sig, verdict] => {
                let public = bytes(public);
                let key = EncodedVerifyingKey::<MlDsa65>::try_from(&public[..]).expect("a 1,952-byte key");
                let valid = Signature::<MlDsa65>::try_from(&bytes(sig)[..]).is_ok_and(|sig| {
                    VerifyingKey::<MlDsa65>::decode(&key).verify_with_context(&bytes(msg), &bytes(ctx), &sig)
                });
                assert_eq!(valid, verdict == "1", "line {}", number + 2);
                if valid { accepted += 1 } else { refused += 1 }
            }
            _ => panic!("line {}: unknown line", number + 2),
        }
    }
    // the file is whole: a truncated copy would pass the loop above
    assert_eq!((keygen, siggen, accepted + refused), (25, 15, 15));
    assert!(accepted > 0 && refused > 0);
}
