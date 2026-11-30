//! The sky search, version 3 (`spec/sky-search.md` sections 20 to 24): the miner makes the light curves itself
//! from the full-frame images of TESS. A batch is a strip of rows of one camera CCD over a sector and the pixels of
//! the stars in it. The miner reads only those rows of each image, measures each star in a 3 x 3 aperture, then
//! prepares and searches the light curves as in version 2.

use crate::archive::{Star, curve, pack};
use crate::fits::{self, Value};

/// Most stars in a batch of version 3.
pub const MOST_STARS: usize = 2048;
/// Most rows in a strip.
pub const MOST_ROWS: usize = 64;
/// Where the full-frame images are in the archive.
pub const ROOT: &str = "tess/public/ffi/";
const VERSION: u16 = 3;
const HEAD_BYTES: usize = 56;
const APERTURE: usize = 1;
const RING: (usize, usize) = (3, 4);
const LEAST_RING: usize = 28;
const HEAD: usize = 23040;

/// One star of a strip.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Target {
    /// Column of the aperture center, from 0.
    pub column: usize,
    /// Row of the aperture center in the image, from 0.
    pub row: usize,
    /// Search the light curve with its flux flipped.
    pub flipped: bool,
}

/// A batch of version 3 (section 21).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Strip {
    /// TESS sector.
    pub sector: u16,
    /// Camera, 1 to 4.
    pub camera: u8,
    /// CCD, 1 to 4.
    pub ccd: u8,
    /// Number of images of the sector and CCD.
    pub images: usize,
    /// BLAKE3 of their keys, each followed by a newline.
    pub digest: [u8; 32],
    /// First row of the strip in the image.
    pub first: usize,
    /// Rows in the strip.
    pub rows: usize,
    /// The stars.
    pub stars: Vec<Target>,
}

fn u16_at(raw: &[u8], at: usize) -> usize {
    usize::from(u16::from_le_bytes([raw[at], raw[at + 1]]))
}

/// A batch of version 3, or `None` when the file breaks a rule of section 21.
#[must_use]
pub fn read_strip(raw: &[u8]) -> Option<Strip> {
    if raw.len() < HEAD_BYTES || &raw[..4] != b"NEBS" || raw[4..6] != VERSION.to_le_bytes() {
        return None;
    }
    let count = u32::from_le_bytes(raw[8..12].try_into().ok()?) as usize;
    let (camera, ccd) = (raw[14], raw[15]);
    let (first, rows) = (u16_at(raw, 52), u16_at(raw, 54));
    if count > MOST_STARS
        || !(9..=MOST_ROWS).contains(&rows)
        || !(1..=4).contains(&camera)
        || !(1..=4).contains(&ccd)
        || raw.len() != HEAD_BYTES + 6 * count
    {
        return None;
    }
    let mut stars = Vec::with_capacity(count);
    for i in 0..count {
        let at = HEAD_BYTES + 6 * i;
        let (flags, zero, column, row) = (raw[at], raw[at + 1], u16_at(raw, at + 2), u16_at(raw, at + 4));
        if flags > 1 || zero != 0 || row < first + RING.1 || row >= first + rows - RING.1 || column < RING.1 {
            return None;
        }
        stars.push(Target { column, row, flipped: flags == 1 });
    }
    Some(Strip {
        sector: u16::from_le_bytes([raw[12], raw[13]]),
        camera,
        ccd,
        images: u32::from_le_bytes(raw[16..20].try_into().ok()?) as usize,
        digest: raw[20..52].try_into().ok()?,
        first,
        rows,
        stars,
    })
}

/// BLAKE3 of the keys in their order, each followed by a newline.
#[must_use]
pub fn keys_hash(keys: &[String]) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    for k in keys {
        h.update(k.as_bytes());
        h.update(b"\n");
    }
    *h.finalize().as_bytes()
}

/// What a miner reads from the archive: listings and byte ranges.
pub trait Source: Sync {
    /// Why a read failed.
    type Error: Send;
    /// Bytes `a` to `b` of a file; with `short`, a file that ends before `b` gives what it has.
    ///
    /// # Errors
    /// When the file cannot be read.
    fn range(&self, key: &str, a: usize, b: usize, short: bool) -> Result<Vec<u8>, Self::Error>;
    /// The folders (`dirs`) or the keys under `prefix`.
    ///
    /// # Errors
    /// When the listing cannot be read.
    fn list(&self, prefix: &str, dirs: bool) -> Result<Vec<String>, Self::Error>;
}

/// The calibrated full-frame images of one CCD in a sector, sorted (section 21).
///
/// # Errors
/// When a listing fails.
pub fn image_keys<S: Source>(src: &S, sector: u16, camera: u8, ccd: u8) -> Result<Vec<String>, S::Error> {
    let mut keys = Vec::new();
    for year in src.list(&format!("{ROOT}s{sector:04}/"), true)? {
        for day in src.list(&year, true)? {
            keys.extend(
                src.list(&format!("{day}{camera}-{ccd}/"), false)?.into_iter().filter(|k| k.ends_with("_ffic.fits")),
            );
        }
    }
    keys.sort();
    Ok(keys)
}

/// One image: the middle of its exposure, its quality flags, where its pixels start, its width and its height.
struct Image {
    time: f64,
    quality: i64,
    start: usize,
    width: usize,
    height: usize,
}

fn plain(h: &fits::Header, key: &str) -> Option<String> {
    match h.get(key)? {
        Value::Plain(s) => Some(s.clone()),
        Value::Text(_) => None,
    }
}

fn image<S: Source>(src: &S, key: &str) -> Result<Option<Image>, S::Error> {
    let (mut raw, mut want) = (Vec::new(), HEAD);
    let parsed = loop {
        let more = src.range(key, raw.len(), want - 1, true)?;
        raw.extend_from_slice(&more);
        let parsed = fits::header(&raw, 0).and_then(|(w, at)| fits::header(&raw, at).map(|(i, start)| (w, i, start)));
        if parsed.is_some() || want >= 8 * HEAD || raw.len() < want {
            break parsed;
        }
        want *= 2;
    };
    let Some((words, img, start)) = parsed else { return Ok(None) };
    let int = |h: &fits::Header, k: &str| plain(h, k).and_then(|s| s.parse::<i64>().ok());
    let float = |k: &str| plain(&words, k).and_then(|s| s.replace('D', "E").parse::<f64>().ok());
    let naxis_ok = !words.contains_key("NAXIS") || int(&words, "NAXIS") == Some(0);
    if plain(&words, "SIMPLE").as_deref() != Some("T")
        || !naxis_ok
        || img.get("XTENSION") != Some(&Value::Text("IMAGE".into()))
        || int(&img, "BITPIX") != Some(-32)
    {
        return Ok(None);
    }
    let (Some(a), Some(b), Some(quality), Some(width), Some(height)) =
        (float("TSTART"), float("TSTOP"), int(&img, "DQUALITY"), int(&img, "NAXIS1"), int(&img, "NAXIS2"))
    else {
        return Ok(None);
    };
    let (Ok(width), Ok(height)) = (usize::try_from(width), usize::try_from(height)) else { return Ok(None) };
    Ok(Some(Image { time: (a + b) / 2.0, quality, start, width, height }))
}

/// The flux of the star at column `c`, row `r` of a strip (rows of `width` values), or `None` (section 23).
fn photometry(rows: &[f64], width: usize, c: usize, r: usize) -> Option<f64> {
    let mut ring = Vec::with_capacity(56);
    for i in r - RING.1..=r + RING.1 {
        for j in c - RING.1..=c + RING.1 {
            let v = rows[i * width + j];
            if i.abs_diff(r).max(j.abs_diff(c)) >= RING.0 && v.is_finite() {
                ring.push(v);
            }
        }
    }
    if ring.len() < LEAST_RING {
        return None;
    }
    ring.sort_unstable_by(f64::total_cmp);
    let h = ring.len() / 2;
    let bg = if ring.len() % 2 == 1 { ring[h] } else { (ring[h - 1] + ring[h]) / 2.0 };
    let mut total = 0.0;
    for i in r - APERTURE..=r + APERTURE {
        for j in c - APERTURE..=c + APERTURE {
            let v = rows[i * width + j];
            if !v.is_finite() {
                return None;
            }
            total += v - bg;
        }
    }
    Some(total)
}

/// Why a strip gave no result.
#[derive(Debug)]
#[non_exhaustive]
pub enum StripError<E> {
    /// The batch breaks a rule of section 21.
    Batch,
    /// The archive does not hold the images the batch names, or an image is not one the job reads.
    Images,
    /// A read failed.
    Read(E),
}

/// One image measured: its time and the flux of each star, `None` when flagged.
type Measured = Option<(f64, Vec<Option<f64>>)>;

/// The result file of version 3 of a strip batch, the images shared between `threads` threads.
///
/// # Errors
/// When the batch is refused, the archive does not hold the images it names, or a read fails: no result is sent.
pub fn run_strip<S: Source>(raw: &[u8], src: &S, threads: usize) -> Result<Vec<u8>, StripError<S::Error>> {
    let strip = read_strip(raw).ok_or(StripError::Batch)?;
    let keys = image_keys(src, strip.sector, strip.camera, strip.ccd).map_err(StripError::Read)?;
    if keys.len() != strip.images || keys_hash(&keys) != strip.digest {
        return Err(StripError::Images);
    }
    let one = |key: &String| -> Result<Measured, StripError<S::Error>> {
        let img = image(src, key).map_err(StripError::Read)?.ok_or(StripError::Images)?;
        if img.quality != 0 {
            return Ok(None);
        }
        if strip.first + strip.rows > img.height || strip.stars.iter().any(|s| s.column + RING.1 >= img.width) {
            return Err(StripError::Images);
        }
        let a = img.start + strip.first * img.width * 4;
        let bytes = src.range(key, a, a + strip.rows * img.width * 4 - 1, false).map_err(StripError::Read)?;
        let rows: Vec<f64> =
            bytes.chunks_exact(4).map(|b| f64::from(f32::from_be_bytes([b[0], b[1], b[2], b[3]]))).collect();
        Ok(Some((
            img.time,
            strip.stars.iter().map(|s| photometry(&rows, img.width, s.column, s.row - strip.first)).collect(),
        )))
    };
    let per = keys.len().div_ceil(threads.max(1)).max(1);
    let mut measured: Vec<Result<Measured, StripError<S::Error>>> = (0..keys.len()).map(|_| Ok(None)).collect();
    std::thread::scope(|scope| {
        for (some, out) in keys.chunks(per).zip(measured.chunks_mut(per)) {
            let one = &one;
            scope.spawn(move || {
                for (k, o) in some.iter().zip(out) {
                    *o = one(k);
                }
            });
        }
    });
    let mut images = Vec::with_capacity(keys.len());
    for m in measured {
        if let Some(m) = m? {
            images.push(m);
        }
    }
    let mut out = Vec::new();
    out.extend_from_slice(b"NEBR");
    out.extend_from_slice(&VERSION.to_le_bytes());
    out.extend_from_slice(&[0, 0]);
    out.extend_from_slice(blake3::hash(raw).as_bytes());
    out.extend_from_slice(&(strip.stars.len() as u32).to_le_bytes());
    for (i, target) in strip.stars.iter().enumerate() {
        let (mut t, mut f) = (Vec::with_capacity(images.len()), Vec::with_capacity(images.len()));
        for (time, flux) in &images {
            if let Some(v) = flux[i] {
                t.push(*time);
                f.push(v);
            }
        }
        let star: Star = curve(&t, &f);
        out.extend_from_slice(&pack(star, target.flipped));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    /// An archive in memory.
    struct Fake(BTreeMap<String, Vec<u8>>);

    impl Source for Fake {
        type Error = ();
        fn range(&self, key: &str, a: usize, b: usize, short: bool) -> Result<Vec<u8>, ()> {
            let data = self.0.get(key).ok_or(())?;
            if a >= data.len() || (b >= data.len() && !short) {
                return Err(());
            }
            Ok(data[a..=b.min(data.len() - 1)].to_vec())
        }
        fn list(&self, prefix: &str, dirs: bool) -> Result<Vec<String>, ()> {
            let under = self.0.keys().filter_map(|k| k.strip_prefix(prefix));
            Ok(if dirs {
                let set: std::collections::BTreeSet<String> =
                    under.filter_map(|u| u.split_once('/').map(|(d, _)| format!("{prefix}{d}/"))).collect();
                set.into_iter().collect()
            } else {
                under.map(|u| format!("{prefix}{u}")).collect()
            })
        }
    }

    fn block(cards: &[String]) -> Vec<u8> {
        let mut text: String =
            cards.iter().chain(std::iter::once(&"END".to_string())).map(|c| format!("{c:80}")).collect();
        while !text.len().is_multiple_of(2880) {
            text.push(' ');
        }
        text.into_bytes()
    }

    const STARS: [(usize, usize, f64, usize, f64); 3] =
        [(10, 9, 400.0, 389, 0.05), (25, 12, 300.0, 233, 0.08), (40, 10, 50.0, 300, 0.0)];

    /// The image of `images.py synthetic_image`, built from the same integers.
    fn synthetic(seed: u64, index: usize, width: usize, height: usize, quality: i64) -> Vec<u8> {
        let t0 = 3000.0 + index as f64 * (10.0 / 1440.0);
        let mut out = block(&[
            "SIMPLE  =                    T".into(),
            "BITPIX  =                    8".into(),
            "NAXIS   =                    0".into(),
            format!("TSTART  = {t0:?}"),
            format!("TSTOP   = {:?}", t0 + 10.0 / 1440.0),
        ]);
        out.extend(block(&[
            "XTENSION= 'IMAGE   '".into(),
            "BITPIX  =                  -32".into(),
            "NAXIS   =                    2".into(),
            format!("NAXIS1  = {width:20}"),
            format!("NAXIS2  = {height:20}"),
            format!("DQUALITY= {quality:20}"),
        ]));
        let mut x = seed.wrapping_mul(1_000_003).wrapping_add(index as u64);
        let mut pix = vec![0.0f64; width * height];
        for p in &mut pix {
            x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            *p = 100.0 + (((x >> 33) % 21) as f64 - 10.0) * 0.5;
        }
        for &(c, r, peak, period, depth) in &STARS {
            let level = if index % period < 4 { peak * (1.0 - depth) } else { peak };
            for i in [r - 1, r, r + 1] {
                for j in [c - 1, c, c + 1] {
                    pix[i * width + j] += if (i, j) == (r, c) { level } else { level * 0.25 };
                }
            }
        }
        if index == 7 {
            pix[(STARS[0].1 + 4) * width + STARS[0].0 + 4] = f64::NAN;
        }
        let mut data: Vec<u8> = pix.iter().flat_map(|&v| (v as f32).to_be_bytes()).collect();
        while !data.len().is_multiple_of(2880) {
            data.push(0);
        }
        out.extend(data);
        out
    }

    fn unhex(s: &str) -> Vec<u8> {
        (0..s.len() / 2).map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap()).collect()
    }

    /// The shared vectors of version 3: each record and the result file agree with the reference.
    #[test]
    fn vectors() {
        let mut files = BTreeMap::new();
        for i in 0..2100 {
            let day = 200 + i * 10 / 1440;
            let key = format!("{ROOT}s0090/2025/{day:03}/3-2/tess2025{day:03}{i:06}-s0090-3-2-0000-s_ffic.fits");
            files.insert(key, synthetic(9, i, 52, 24, i64::from(i == 100)));
        }
        let fake = Fake(files);
        let text = include_str!("../../../../vectors/sky-search-images.txt");
        let mut lines = text.lines();
        assert_eq!(lines.next(), Some("neb-sky-search-images-vectors 1"));
        let mut records = Vec::new();
        for line in lines {
            let f: Vec<&str> = line.split(' ').collect();
            match f[0] {
                "record" => records.push((f[1].to_string(), f[2].to_string(), f[3].to_string())),
                "batch" => {
                    let raw = unhex(f[1]);
                    let strip = read_strip(&raw).unwrap();
                    assert_eq!(strip.stars.len(), records.len());
                    let result = run_strip(&raw, &fake, 3).unwrap();
                    let mut at = 44;
                    for (status, n, hash) in &records {
                        let len = 52 + usize::from(u16::from_le_bytes([result[at + 2], result[at + 3]])) + 512;
                        let rec = &result[at..at + len];
                        assert_eq!(rec[0].to_string(), *status);
                        assert_eq!(u16::from_le_bytes([rec[2], rec[3]]).to_string(), *n);
                        assert_eq!(blake3::hash(rec).to_hex().as_str(), hash);
                        at += len;
                    }
                    assert_eq!(blake3::hash(&result).to_hex().as_str(), f[2]);
                    let mut other = raw.clone();
                    other[20] ^= 1; // another image list
                    assert!(matches!(run_strip(&other, &fake, 1), Err(StripError::Images)));
                }
                other => panic!("unknown line {other}"),
            }
        }
    }

    #[test]
    fn aperture() {
        let mut rows = vec![2.0; 81];
        rows[4 * 9 + 4] = 10.0;
        assert_eq!(photometry(&rows, 9, 4, 4), Some(8.0));
        for i in 0..9 {
            for j in 0..9 {
                if (i == 0 || i == 8 || j == 0 || j == 8) && !(i == 8 && j == 8) {
                    rows[i * 9 + j] = f64::NAN;
                }
            }
        }
        assert_eq!(photometry(&rows, 9, 4, 4), None, "fewer than 28 pixels of background");
    }
}
