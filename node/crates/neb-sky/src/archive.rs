//! The sky search, version 2 (`spec/sky-search.md` sections 14 to 19): the batch names light curve files of the
//! public archive, and the miner reads them. Each file becomes hourly slots by a fixed order of 64-bit float
//! operations (section 16), so two machines return the same bytes; then the search of version 1 runs on the slots.
//! Version 5 (sections 29 to 31) reads the same files into slots of ten minutes and searches them for short
//! brightenings on a grid of its own: the job [`PULSES`] next to [`DIPS`].

use crate::{DIP_GRID, ENTRY_BYTES, Grid, KEEP, NO_DATA, PULSE_GRID, fits};

/// The public bucket the keys are read from, over plain HTTP.
pub const ARCHIVE_HOST: &str = "stpubdata.s3.amazonaws.com";
/// Every key starts with this.
pub const PREFIX: &str = "mast/hlsp/tglc/s";
/// Most items in a batch of version 2.
pub const MOST_ITEMS: usize = 256;
/// Bytes of a record before its slots.
pub const HEAD_BYTES: usize = 52;
const FAINT: f64 = 13.5;
const SCALE: f64 = 16.0;

/// What became of one light curve (section 17).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Status {
    /// Read and searched.
    Searched = 0,
    /// TESS magnitude 13.5 or brighter.
    NotFaint = 1,
    /// Fewer points than the job asks for.
    TooFew = 2,
    /// No hour left after cleaning, or more than `MAX_SLOTS` hours.
    Unusable = 3,
    /// Not a light curve file this job reads.
    Unreadable = 4,
    /// The archive answered 404.
    Missing = 5,
}

/// One item of a batch of version 2.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Item {
    /// The key of the file in the archive.
    pub key: String,
    /// Search the light curve with its flux flipped.
    pub flipped: bool,
}

/// A key the job accepts: the prefix, a four-digit sector, then letters, digits, `_`, `.`, `/` and `-`, ending in
/// `.fits`, with no `..`.
#[must_use]
pub fn valid_key(key: &str) -> bool {
    let Some(rest) = key.strip_prefix(PREFIX) else { return false };
    let (sector, tail) = rest.split_at(rest.len().min(4));
    sector.len() == 4
        && sector.bytes().all(|b| b.is_ascii_digit())
        && tail.len() > 6
        && tail.len() <= 206
        && tail.starts_with('/')
        && tail.ends_with(".fits")
        && !key.contains("..")
        && tail[1..].bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'/' | b'-'))
}

/// A job of this family: the version of its files, the grid of its search, and how a light curve becomes slots.
#[derive(Debug)]
pub struct Job {
    /// The version of its batch and result files.
    pub version: u16,
    /// What its search folds the slots with.
    pub grid: &'static Grid,
    /// Days of the running median that is the trend.
    window: f64,
    /// Slots in a day.
    per_day: f64,
    /// Added to a time in slots before it is rounded down: 0.5 gives the nearest slot.
    offset: f64,
    /// Looks for what rises: the cleaning drops the deep dips and keeps every rise, and the slots change sign.
    rises: bool,
}

/// Version 2 (section 16): dips in hourly slots.
pub static DIPS: Job = Job { version: 2, grid: &DIP_GRID, window: 1.0, per_day: 24.0, offset: 0.0, rises: false };
/// Version 5 (section 30): short brightenings in slots of ten minutes.
pub static PULSES: Job = Job { version: 5, grid: &PULSE_GRID, window: 0.25, per_day: 144.0, offset: 0.5, rises: true };

/// The items of a batch of version 2, or `None` when the file breaks a rule of section 15.
#[must_use]
pub fn read_list(raw: &[u8]) -> Option<Vec<Item>> {
    DIPS.read_list(raw)
}

/// Reads one light curve file for version 2 (section 16).
#[must_use]
pub fn star(raw: &[u8]) -> Star {
    DIPS.star(raw)
}

/// A light curve of version 2 from section 16 step 3 on: the rows with a finite time and a finite flux above 0, in
/// their order. The TIC, RA, Dec and magnitude are zero.
#[must_use]
pub fn curve(t: &[f64], f: &[f64]) -> Star {
    DIPS.curve(t, f)
}

/// The bytes of one light curve in a result of version 2 (section 18); `raw` is `None` when the archive answered
/// 404.
#[must_use]
pub fn record(raw: Option<&[u8]>, flipped: bool) -> Vec<u8> {
    DIPS.record(raw, flipped)
}

/// The bytes of one record of version 2 (section 18): the slots flipped when asked, and searched when the status
/// is 0.
#[must_use]
pub fn pack(s: Star, flipped: bool) -> Vec<u8> {
    DIPS.pack(s, flipped)
}

/// The result file of a batch of version 2, the items shared between `threads` threads; `get` downloads a key.
/// `None` when the batch is refused; the first error of `get` otherwise.
///
/// # Errors
/// The first error of `get`: a result is only sent when every file was read.
pub fn run_list<E: Send>(
    raw: &[u8],
    threads: usize,
    get: &(dyn Fn(&str) -> Result<Fetched, E> + Sync),
) -> Option<Result<Vec<u8>, E>> {
    DIPS.run_list(raw, threads, get)
}

fn read_items(raw: &[u8], version: u16) -> Option<Vec<Item>> {
    if raw.len() < 12 || &raw[..4] != b"NEBS" || raw[4..6] != version.to_le_bytes() {
        return None;
    }
    let count = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]) as usize;
    if count > MOST_ITEMS {
        return None;
    }
    let (mut items, mut at) = (Vec::with_capacity(count), 12);
    for _ in 0..count {
        let head = raw.get(at..at + 4)?;
        let n = usize::from(u16::from_le_bytes([head[2], head[3]]));
        let key = std::str::from_utf8(raw.get(at + 4..at + 4 + n)?).ok()?;
        if head[0] > 1 || !valid_key(key) {
            return None;
        }
        items.push(Item { key: key.to_string(), flipped: head[0] == 1 });
        at += 4 + n;
    }
    (at == raw.len()).then_some(items)
}

/// The median of `v`, which it reorders: the middle value, or the mean of the two middle values computed as
/// `(a + b) / 2`. `v` holds no NaN.
fn median(v: &mut [f64]) -> f64 {
    v.sort_unstable_by(f64::total_cmp);
    let h = v.len() / 2;
    if v.len() % 2 == 1 { v[h] } else { (v[h - 1] + v[h]) / 2.0 }
}

fn median_of(v: &[f64]) -> f64 {
    median(&mut v.to_vec())
}

/// The scaled median of the absolute deviations: `1.4826 * median(|v - median(v)|)`.
fn spread(v: &[f64]) -> f64 {
    let m = median_of(v);
    1.4826 * median(&mut v.iter().map(|x| (x - m).abs()).collect::<Vec<_>>())
}

/// The slots, the time of slot 0 and the scale of a light curve, `f` already divided by its median; `None` when no
/// slot is left or there are more slots than the grid takes (section 16, steps 5 to 8, and section 30).
fn slots(t: &[f64], f: &[f64], job: &Job) -> Option<(Vec<i8>, f64, f64)> {
    let len = t.len();
    let step = median(&mut t.windows(2).map(|w| w[1] - w[0]).collect::<Vec<_>>());
    let w = 1.0 / step;
    if !w.is_finite() || w >= 9.0e15 {
        return None;
    }
    let n = 3usize.max(((job.window / step) as usize) | 1);
    // a running median of the window, the ends padded with the first and the last value
    let h = n / 2;
    let padded: Vec<f64> =
        std::iter::repeat_n(f[0], h).chain(f.iter().copied()).chain(std::iter::repeat_n(f[len - 1], h)).collect();
    let mut window = vec![0.0; n];
    let flat: Vec<f64> = (0..len)
        .map(|i| {
            window.copy_from_slice(&padded[i..i + n]);
            let trend = median(&mut window);
            f[i] / (if trend > 0.0 { trend } else { 1.0 }) - 1.0
        })
        .collect();
    // flares out (or the deep dips, when the job looks for what rises), and the first day after each gap and the
    // last quarter day before it
    let far = 4.0 * spread(&flat);
    let mut keep: Vec<bool> = if job.rises {
        let limit = median_of(&flat) - far;
        flat.iter().map(|&x| x > limit).collect()
    } else {
        let limit = median_of(&flat) + far;
        flat.iter().map(|&x| x < limit).collect()
    };
    let mut starts = vec![t[0]];
    let mut ends = Vec::new();
    for i in 0..len - 1 {
        if t[i + 1] - t[i] > 0.3 {
            ends.push(t[i]);
            starts.push(t[i + 1]);
        }
    }
    ends.push(t[len - 1]);
    for (&a, &b) in starts.iter().zip(&ends) {
        for (k, &ti) in keep.iter_mut().zip(t) {
            if (ti >= a && ti < a + 1.0) || (ti > b - 0.25 && ti <= b) {
                *k = false;
            }
        }
    }
    // the median of each slot
    let mut hours: Vec<(i64, f64)> = (0..len)
        .filter(|&i| keep[i])
        .map(|i| (((t[i] - t[0]) * job.per_day + job.offset).floor() as i64, flat[i]))
        .collect();
    hours.sort_by_key(|&(k, _)| k); // stable: each slot keeps its points in their order
    let last = hours.last()?.0;
    if last < 0 || last >= job.grid.max_slots as i64 {
        return None;
    }
    let mut used = Vec::new();
    let mut med = Vec::new();
    for group in hours.chunk_by(|a, b| a.0 == b.0) {
        used.push(group[0].0 as usize);
        med.push(median(&mut group.iter().map(|g| g.1).collect::<Vec<_>>()));
    }
    let mut scale = spread(&med);
    if scale == 0.0 {
        scale = 1e-4;
    }
    let mut x = vec![NO_DATA; last as usize + 1];
    for (&k, &m) in used.iter().zip(&med) {
        let v = (m / scale * SCALE).round_ties_even().clamp(-127.0, 127.0) as i8;
        x[k] = if job.rises { -v } else { v }; // a brightening is a negative slot, as a dip is in version 2
    }
    Some((x, t[0], scale))
}

/// What fetching a key gives: the file, or `None` when the archive answered 404.
pub type Fetched = Option<Vec<u8>>;

/// What a light curve file gives: the status, the TIC, RA, Dec and TESS magnitude, the slots, the time of slot 0
/// and the scale (section 16).
#[derive(Clone, Debug, PartialEq)]
pub struct Star {
    /// What became of it.
    pub status: Status,
    /// TIC number, RA, Dec and TESS magnitude from the primary header; zero when the file is unreadable.
    pub meta: (u64, f64, f64, f64),
    /// The slots; empty unless searched.
    pub slots: Vec<i8>,
    /// Time of slot 0 (TESS barycentric days) and the scale of the slots in relative flux; zero unless searched.
    pub start: f64,
    /// The scatter of the slot medians, in relative flux.
    pub scale: f64,
}

impl Star {
    fn empty(status: Status, meta: (u64, f64, f64, f64)) -> Self {
        Star { status, meta, slots: Vec::new(), start: 0.0, scale: 0.0 }
    }
}

impl Job {
    /// The items of a batch of this job, or `None` when the file breaks a rule of section 15.
    #[must_use]
    pub fn read_list(&self, raw: &[u8]) -> Option<Vec<Item>> {
        read_items(raw, self.version)
    }

    /// Reads one light curve file (section 16).
    #[must_use]
    pub fn star(&self, raw: &[u8]) -> Star {
        let unreadable = Star::empty(Status::Unreadable, (0, 0.0, 0.0, 0.0));
        let Some((words, cols)) = fits::read(raw) else { return unreadable };
        let float = |k: &str| words.get(k).and_then(fits::Value::float);
        let (Some(tic), Some(ra), Some(dec), Some(tmag)) =
            (words.get("TICID").and_then(fits::Value::whole), float("RA_OBJ"), float("DEC_OBJ"), float("TESSMAG"))
        else {
            return unreadable;
        };
        let (Some(t), Some(f), Some(a), Some(b)) =
            (cols.get("time"), cols.get("cal_aper_flux"), cols.get("TESS_flags"), cols.get("TGLC_flags"))
        else {
            return unreadable;
        };
        let meta = (tic, ra, dec, tmag);
        if tmag.partial_cmp(&FAINT) != Some(std::cmp::Ordering::Greater) {
            return Star::empty(Status::NotFaint, meta);
        }
        let flagged: Vec<usize> = (0..t.len()).filter(|&i| a[i] == 0.0 && b[i] == 0.0).collect();
        let t: Vec<f64> = flagged.iter().map(|&i| t[i]).collect();
        let f: Vec<f64> = flagged.iter().map(|&i| f[i]).collect();
        Star { meta, ..self.curve(&t, &f) }
    }

    /// A light curve from section 16 step 3 on: the rows with a finite time and a finite flux above 0, in their order.
    /// The TIC, RA, Dec and magnitude are zero.
    #[must_use]
    pub fn curve(&self, t: &[f64], f: &[f64]) -> Star {
        let meta = (0, 0.0, 0.0, 0.0);
        let ok: Vec<usize> = (0..t.len()).filter(|&i| t[i].is_finite() && f[i].is_finite() && f[i] > 0.0).collect();
        let t: Vec<f64> = ok.iter().map(|&i| t[i]).collect();
        let mut f: Vec<f64> = ok.iter().map(|&i| f[i]).collect();
        // about 14 days: 2,000 points every 10 minutes (sectors 27 and later), 660 every 30 minutes before
        let enough = if t.len() < 2 || median(&mut t.windows(2).map(|w| w[1] - w[0]).collect::<Vec<_>>()) < 0.0125 {
            2000
        } else {
            660
        };
        if t.len() < enough {
            return Star::empty(Status::TooFew, meta);
        }
        if t.iter().any(|&ti| ti < t[0]) {
            return Star::empty(Status::Unusable, meta); // slots are counted from the first time
        }
        let level = median_of(&f);
        f.iter_mut().for_each(|v| *v /= level);
        match slots(&t, &f, self) {
            Some((slots, start, scale)) => Star { status: Status::Searched, meta, slots, start, scale },
            None => Star::empty(Status::Unusable, meta),
        }
    }

    /// The bytes of one light curve in a result (section 18); `raw` is `None` when the archive answered 404.
    #[must_use]
    pub fn record(&self, raw: Option<&[u8]>, flipped: bool) -> Vec<u8> {
        self.pack(raw.map_or_else(|| Star::empty(Status::Missing, (0, 0.0, 0.0, 0.0)), |r| self.star(r)), flipped)
    }

    /// The bytes of one record (section 18): the slots flipped when asked, and searched when the status is 0.
    #[must_use]
    pub fn pack(&self, mut s: Star, flipped: bool) -> Vec<u8> {
        if flipped {
            s.slots.iter_mut().filter(|v| **v != NO_DATA).for_each(|v| *v = -*v);
        }
        let mut out = Vec::with_capacity(HEAD_BYTES + s.slots.len() + KEEP * ENTRY_BYTES);
        out.extend_from_slice(&[s.status as u8, 0]);
        out.extend_from_slice(&(s.slots.len() as u16).to_le_bytes());
        out.extend_from_slice(&s.meta.0.to_le_bytes());
        for v in [s.meta.1, s.meta.2, s.meta.3, s.start, s.scale] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend(s.slots.iter().map(|&v| v as u8));
        let entries = if s.status == Status::Searched { self.grid.search(&s.slots) } else { Default::default() };
        for e in &entries {
            out.extend_from_slice(&e.score.to_le_bytes());
            out.extend_from_slice(&e.period.to_le_bytes());
            out.extend_from_slice(&e.start.to_le_bytes());
            out.extend_from_slice(&[e.width, 0]);
        }
        out
    }

    /// The result file of a batch, the items shared between `threads` threads; `get` downloads a key. `None` when the
    /// batch is refused; the first error of `get` otherwise.
    ///
    /// # Errors
    /// The first error of `get`: a result is only sent when every file was read.
    pub fn run_list<E: Send>(
        &self,
        raw: &[u8],
        threads: usize,
        get: &(dyn Fn(&str) -> Result<Fetched, E> + Sync),
    ) -> Option<Result<Vec<u8>, E>> {
        let items = self.read_list(raw)?;
        let mut records: Vec<Option<Result<Vec<u8>, E>>> = (0..items.len()).map(|_| None).collect();
        let per = items.len().div_ceil(threads.max(1)).max(1);
        std::thread::scope(|scope| {
            for (some, out) in items.chunks(per).zip(records.chunks_mut(per)) {
                scope.spawn(move || {
                    for (item, o) in some.iter().zip(out) {
                        *o = Some(get(&item.key).map(|file| self.record(file.as_deref(), item.flipped)));
                    }
                });
            }
        });
        let mut out = Vec::new();
        out.extend_from_slice(b"NEBR");
        out.extend_from_slice(&self.version.to_le_bytes());
        out.extend_from_slice(&[0, 0]);
        out.extend_from_slice(blake3::hash(raw).as_bytes());
        out.extend_from_slice(&(items.len() as u32).to_le_bytes());
        for r in records {
            match r? {
                Ok(bytes) => out.extend_from_slice(&bytes),
                Err(e) => return Some(Err(e)),
            }
        }
        Some(Ok(out))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys() {
        assert!(valid_key("mast/hlsp/tglc/s0055/cam1-ccd1/0065/hlsp_tglc_tess_ffi_gaiaid-1-s0055_llc.fits"));
        for bad in [
            "mast/hlsp/tglc/s55/a.fits",
            "mast/hlsp/tglc/s0055/../x.fits",
            "mast/hlsp/tglc/s0055/a b.fits",
            "mast/hlsp/qlp/s0055/a.fits",
            "mast/hlsp/tglc/s0055/a.txt",
            "mast/hlsp/tglc/s0055/.fits",
        ] {
            assert!(!valid_key(bad), "{bad}");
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

    /// The light curve file of `archive.py synthetic`, built from the same integers.
    fn synthetic(seed: u64, n: usize, cadence: f64, tmag: f64, tic: u64, points: usize, factor: f64) -> Vec<u8> {
        let mut out = block(&[
            "SIMPLE  =                    T".into(),
            "BITPIX  =                    8".into(),
            "NAXIS   =                    0".into(),
            format!("TICID   = '{tic}'"),
            "RA_OBJ  =    244.7384645411914".into(),
            "DEC_OBJ =    19.17581333743008".into(),
            format!("TESSMAG =    {tmag:?}"),
        ]);
        let cols =
            [("time", "D"), ("cal_aper_flux", "E"), ("cadence_num", "J"), ("TESS_flags", "I"), ("TGLC_flags", "I")];
        let mut cards: Vec<String> = [
            "XTENSION= 'BINTABLE'",
            "BITPIX  =                    8",
            "NAXIS   =                    2",
            "NAXIS1  =                   20",
        ]
        .iter()
        .map(|s| (*s).to_string())
        .collect();
        cards.push(format!("NAXIS2  = {n:20}"));
        cards.extend(
            ["PCOUNT  =                    0", "GCOUNT  =                    1", "TFIELDS =                    5"]
                .map(String::from),
        );
        cards.extend(cols.iter().enumerate().map(|(i, (c, _))| format!("TTYPE{}  = '{c}'", i + 1)));
        cards.extend(cols.iter().enumerate().map(|(i, (_, k))| format!("TFORM{}  = '{k}'", i + 1)));
        out.extend(block(&cards));
        let mut x = seed;
        let mut data = Vec::new();
        for i in 0..n {
            x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            let v = 1000.0 + (((x >> 33) % 2001) as f64 - 1000.0) * 0.002;
            let t = 2400.0 + i as f64 * (cadence / 1440.0) + if i >= 1700 { 0.5 } else { 0.0 };
            let f = if i % 389 < points { v * factor } else { v };
            data.extend_from_slice(&t.to_be_bytes());
            data.extend_from_slice(&(f as f32).to_be_bytes());
            data.extend_from_slice(&(i as i32).to_be_bytes());
            data.extend_from_slice(&i16::from(i % 50 == 7).to_be_bytes());
            data.extend_from_slice(&0i16.to_be_bytes());
        }
        while !data.len().is_multiple_of(2880) {
            data.push(0);
        }
        out.extend(data);
        out
    }

    fn unhex(s: &str) -> Vec<u8> {
        (0..s.len() / 2).map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap()).collect()
    }

    /// The shared vectors of a job: each record and the result file agree with the reference.
    fn vectors_of(job: &Job, text: &str, head: &str) {
        let mut lines = text.lines();
        assert_eq!(lines.next(), Some(head));
        let mut files = std::collections::HashMap::new();
        let mut seen = 0;
        for line in lines {
            let f: Vec<&str> = line.split(' ').collect();
            match f[0] {
                "file" => {
                    // a dip of 14 points at 0.97 unless the line says otherwise
                    let n = |i: usize, or: f64| f.get(i).map_or(or, |v| v.parse::<f64>().unwrap());
                    let file = synthetic(
                        n(2, 0.0) as u64,
                        n(3, 0.0) as usize,
                        n(4, 0.0),
                        n(5, 0.0),
                        n(6, 0.0) as u64,
                        n(7, 14.0) as usize,
                        n(8, 0.97),
                    );
                    files.insert(f[1].to_string(), file);
                }
                "bytes" => {
                    files.insert(f[1].to_string(), unhex(f[2]));
                }
                "record" => {
                    let r = job.record(files.get(f[1]).map(Vec::as_slice), f[2] == "1");
                    assert_eq!(r[0].to_string(), f[3], "status of {}", f[1]);
                    assert_eq!(u16::from_le_bytes([r[2], r[3]]).to_string(), f[4], "slots of {}", f[1]);
                    assert_eq!(blake3::hash(&r).to_hex().as_str(), f[5], "record of {} {}", f[1], f[2]);
                    seen += 1;
                }
                "batch" => {
                    let raw = unhex(f[1]);
                    let get = |k: &str| Ok::<_, ()>(files.get(k).cloned());
                    let result = job.run_list(&raw, 3, &get).unwrap().unwrap();
                    assert_eq!(blake3::hash(&result).to_hex().as_str(), f[2]);
                    assert_eq!(
                        job.run_list(&raw, 1, &|_: &str| Err::<Fetched, _>(7)).unwrap(),
                        Err(7),
                        "a failed download sends nothing"
                    );
                    let other = if job.version == 2 { &PULSES } else { &DIPS };
                    assert!(other.read_list(&raw).is_none(), "a batch of one job is not a batch of the other");
                }
                other => panic!("unknown line {other}"),
            }
        }
        assert_eq!(seen, 7);
    }

    #[test]
    fn vectors() {
        vectors_of(
            &DIPS,
            include_str!("../../../../vectors/sky-search-archive.txt"),
            "neb-sky-search-archive-vectors 1",
        );
        assert!(read_list(b"NEBS\x02\0\0\0\x01\0\0\0\x00\0\x05\0hello").is_none());
    }

    /// Version 5: the same files read at ten minutes, and the brightenings found.
    #[test]
    fn pulse_vectors() {
        vectors_of(&PULSES, include_str!("../../../../vectors/sky-search-pulse.txt"), "neb-sky-search-pulse-vectors 1");
    }

    #[test]
    fn medians() {
        assert_eq!(median(&mut [3.0, 1.0, 2.0]), 2.0);
        assert_eq!(median(&mut [4.0, 1.0, 3.0, 2.0]), 2.5);
        assert_eq!(spread(&[1.0, 2.0, 3.0, 4.0, 100.0]), 1.4826);
    }
}
