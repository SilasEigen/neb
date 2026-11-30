//! `cargo run --example record -- FILE...`: for each light curve file, its status, the number of slots and the BLAKE3
//! hash of its record of version 2 (`spec/sky-search.md` section 18), to compare with `science/sky-search/archive.py`.

fn main() {
    for path in std::env::args().skip(1) {
        let raw = std::fs::read(&path).expect("read the file");
        let r = neb_sky::archive::record(Some(&raw), false);
        let name = std::path::Path::new(&path).file_name().map_or(path.clone(), |n| n.to_string_lossy().into_owned());
        println!("{name} {} {} {}", r[0], u16::from_le_bytes([r[2], r[3]]), blake3::hash(&r).to_hex());
    }
}
