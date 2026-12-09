//! Version 4 of the sky search (`spec/sky-search.md`, sections 25 to 28): a search for moving objects in a stack of
//! images the server cleaned. The miner adds the images along straight paths, one pair of speeds after the other,
//! with integers only. The Python reference is `science/sky-search/moving_ref.py`.

use crate::BatchError;

/// Version of the batch and result files.
pub const VERSION: u16 = 4;
/// Most images in a batch: it keeps `n * n * 1024` below 2^63.
pub const MAX_IMAGES: usize = 2048;
/// Most rows, and most columns, of an image.
pub const MAX_SIDE: usize = 512;
/// Most speeds per axis.
pub const MAX_SPEEDS: usize = 255;
/// Bytes of a pair of speeds in a result file: five `i64`.
pub const PAIR_BYTES: usize = 40;
const HEAD: usize = 32;

/// A batch of version 4, read from its file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Stack {
    images: usize,
    rows: usize,
    columns: usize,
    speeds: usize,
    zero: i64,
    least_speed: i64,
    least_weight: i64,
    shifts: Vec<i16>,
    signal: Vec<i16>,
    weight: Vec<u16>,
}

fn u16_at(raw: &[u8], at: usize) -> usize {
    usize::from(u16::from_le_bytes([raw[at], raw[at + 1]]))
}

fn u32_at(raw: &[u8], at: usize) -> i64 {
    i64::from(u32::from_le_bytes([raw[at], raw[at + 1], raw[at + 2], raw[at + 3]]))
}

/// The stack of a batch file.
///
/// # Errors
/// When the header is not a batch of version 4, a size is out of range or the length does not fit.
pub fn read_batch(raw: &[u8]) -> Result<Stack, BatchError> {
    if raw.len() < HEAD || &raw[..4] != b"NEBS" || raw[4..6] != VERSION.to_le_bytes() {
        return Err(BatchError::Header);
    }
    if raw[6..8] != [0; 2] || raw[18..20] != [0; 2] || raw[28..32] != [0; 4] {
        return Err(BatchError::Header);
    }
    let (images, rows, columns, speeds) = (u16_at(raw, 8), u16_at(raw, 10), u16_at(raw, 12), u16_at(raw, 14));
    let zero = u16_at(raw, 16);
    let inside = |v: usize, most: usize| (1..=most).contains(&v);
    if !inside(images, MAX_IMAGES) || !inside(rows, MAX_SIDE) || !inside(columns, MAX_SIDE) {
        return Err(BatchError::Length);
    }
    if !inside(speeds, MAX_SPEEDS) || zero >= speeds {
        return Err(BatchError::Length);
    }
    let (table, pixels) = (images * speeds, images * rows * columns);
    if raw.len() != HEAD + 2 * table + 4 * pixels {
        return Err(BatchError::Length);
    }
    let pairs = |from: usize, count: usize| raw[from..from + 2 * count].chunks_exact(2).map(|b| [b[0], b[1]]);
    Ok(Stack {
        images,
        rows,
        columns,
        speeds,
        zero: zero as i64,
        least_speed: u32_at(raw, 20),
        least_weight: u32_at(raw, 24),
        shifts: pairs(HEAD, table).map(i16::from_le_bytes).collect(),
        signal: pairs(HEAD + 2 * table, pixels).map(i16::from_le_bytes).collect(),
        weight: pairs(HEAD + 2 * table + 2 * pixels, pixels).map(u16::from_le_bytes).collect(),
    })
}

/// The part of an axis of `len` pixels that stays inside the image after a shift.
fn overlap(len: usize, shift: i16) -> std::ops::Range<usize> {
    let s = isize::from(shift);
    let len = len as isize;
    let (from, to) = ((-s).clamp(0, len), (len - s).clamp(0, len));
    from as usize..to.max(from) as usize
}

/// The buffers of one thread: the two sums of every pixel and the signed values that get sorted.
struct Work {
    n: Vec<i32>,
    d: Vec<i32>,
    signed: Vec<i64>,
}

impl Stack {
    /// Pairs of speeds: the entries of a result.
    #[must_use]
    pub fn pairs(&self) -> usize {
        self.speeds * self.speeds
    }

    /// The five integers of the pair of speeds `i` (rows) and `j` (columns): the best score, its pixel, and the three
    /// quartiles of the signed value over the pixels with enough weight.
    fn pair(&self, i: usize, j: usize, work: &mut Work) -> [i64; 5] {
        let (h, w) = (self.rows, self.columns);
        work.n.fill(0);
        work.d.fill(0);
        for k in 0..self.images {
            let (dy, dx) = (self.shifts[k * self.speeds + i], self.shifts[k * self.speeds + j]);
            let (ys, xs) = (overlap(h, dy), overlap(w, dx));
            if xs.is_empty() {
                continue;
            }
            for y in ys {
                let from = (k * h + (y as isize + isize::from(dy)) as usize) * w
                    + (xs.start as isize + isize::from(dx)) as usize;
                let (to, len) = (y * w + xs.start, xs.len());
                // sums stay below 2^31: 2,048 images of at most 65,535 each
                for (sum, &v) in work.n[to..to + len].iter_mut().zip(&self.signal[from..from + len]) {
                    *sum += i32::from(v);
                }
                for (sum, &v) in work.d[to..to + len].iter_mut().zip(&self.weight[from..from + len]) {
                    *sum += i32::from(v);
                }
            }
        }
        let (a, b) = (i as i64 - self.zero, j as i64 - self.zero);
        let fast = a * a + b * b >= self.least_speed;
        let (mut best, mut first) = (0i64, 0i64);
        work.signed.clear();
        for (pixel, (&n, &d)) in work.n.iter().zip(&work.d).enumerate() {
            let (n, d) = (i64::from(n), i64::from(d));
            let q = if d == 0 { 0 } else { n * n * 1024 / d };
            if d < self.least_weight {
                continue;
            }
            work.signed.push(if n < 0 { -q } else { q });
            if fast && n > 0 && q > best {
                (best, first) = (q, pixel as i64); // strictly above: the lowest pixel among ties
            }
        }
        let c = work.signed.len();
        if c == 0 {
            return [best, first, 0, 0, 0];
        }
        let mut at = |rank: usize| *work.signed.select_nth_unstable(rank).1;
        [best, first, at(c / 4), at(c / 2), at(3 * c / 4)]
    }

    /// The entries of the batch, the pairs of speeds shared between `threads` threads.
    #[must_use]
    pub fn search(&self, threads: usize) -> Vec<[i64; 5]> {
        let mut out = vec![[0i64; 5]; self.pairs()];
        let per = out.len().div_ceil(threads.max(1)).max(1);
        std::thread::scope(|scope| {
            for (part, some) in out.chunks_mut(per).enumerate() {
                scope.spawn(move || {
                    let pixels = self.rows * self.columns;
                    let mut work = Work { n: vec![0; pixels], d: vec![0; pixels], signed: Vec::with_capacity(pixels) };
                    for (at, o) in some.iter_mut().enumerate() {
                        let p = part * per + at;
                        *o = self.pair(p / self.speeds, p % self.speeds, &mut work);
                    }
                });
            }
        });
        out
    }
}

/// The result file of a batch file of version 4.
///
/// # Errors
/// When the batch file is refused.
pub fn run(raw: &[u8], threads: usize) -> Result<Vec<u8>, BatchError> {
    let stack = read_batch(raw)?;
    let found = stack.search(threads);
    let mut out = Vec::with_capacity(44 + found.len() * PAIR_BYTES);
    out.extend_from_slice(b"NEBR");
    out.extend_from_slice(&VERSION.to_le_bytes());
    out.extend_from_slice(&[0, 0]);
    out.extend_from_slice(blake3::hash(raw).as_bytes());
    out.extend_from_slice(&(found.len() as u32).to_le_bytes());
    for v in found.iter().flatten() {
        out.extend_from_slice(&v.to_le_bytes());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unhex(s: &str) -> Vec<u8> {
        (0..s.len() / 2).map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap()).collect()
    }

    /// The shared vectors: every batch gives the entries and the result file of the reference, on one thread and on
    /// more threads than it has pairs of speeds.
    #[test]
    fn vectors() {
        let text = include_str!("../../../../vectors/sky-search-moving.txt");
        let mut lines = text.lines();
        assert_eq!(lines.next(), Some("neb-sky-search-moving-vectors 1"));
        let mut batches = 0;
        for line in lines {
            let f: Vec<&str> = line.split(' ').collect();
            assert_eq!(f[0], "batch");
            let raw = unhex(f[1]);
            for threads in [1, 3, 64] {
                let result = run(&raw, threads).unwrap();
                assert_eq!(&result[44..], &unhex(f[2])[..], "entries differ from the reference");
                assert_eq!(blake3::hash(&result).to_hex().as_str(), f[3]);
            }
            batches += 1;
        }
        assert_eq!(batches, 3);
    }

    #[test]
    fn refuses_bad_batches() {
        let text = include_str!("../../../../vectors/sky-search-moving.txt");
        let raw = unhex(text.lines().nth(1).unwrap().split(' ').nth(1).unwrap());
        assert!(read_batch(&raw).is_ok());
        assert_eq!(read_batch(b"NEBS"), Err(BatchError::Header));
        assert_eq!(read_batch(&raw[..raw.len() - 1]), Err(BatchError::Length));
        let mut bad = raw.clone();
        bad.push(0);
        assert_eq!(read_batch(&bad), Err(BatchError::Length));
        for (at, value, why) in [(4, 1, BatchError::Header), (6, 1, BatchError::Header), (28, 1, BatchError::Header)] {
            let mut bad = raw.clone();
            bad[at] = value;
            assert_eq!(read_batch(&bad), Err(why));
        }
        for at in [8, 10, 12, 14] {
            let mut bad = raw.clone();
            bad[at] = 0; // no image, no row, no column, no speed
            assert_eq!(read_batch(&bad), Err(BatchError::Length));
        }
        let mut bad = raw;
        bad[16] = bad[14]; // the speed zero is not one of the speeds
        assert_eq!(read_batch(&bad), Err(BatchError::Length));
    }
}
