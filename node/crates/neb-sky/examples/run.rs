//! Writes the result file of a batch file of version 1 or 4, on every processor thread:
//! `cargo run --release -p neb-sky --example run -- BATCH RESULT`.

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let [_, batch, result] = args.as_slice() else {
        return Err("usage: run BATCH RESULT".into());
    };
    let raw = std::fs::read(batch)?;
    let threads = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
    let moving = raw.get(4..6) == Some(&neb_sky::moving::VERSION.to_le_bytes()[..]);
    let out = if moving { neb_sky::moving::run(&raw, threads) } else { neb_sky::run_threads(&raw, threads) };
    std::fs::write(result, out?)?;
    Ok(())
}
