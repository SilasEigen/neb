//! The little of FITS that a light curve file of the archive needs (`spec/sky-search.md` section 16): the primary
//! header, then the columns of the first binary table, each read as 64-bit floats.

use std::collections::HashMap;

/// One header card value: a string, or the text of a number or a logical.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    /// A quoted string, trailing spaces removed.
    Text(String),
    /// Anything else, the comment removed.
    Plain(String),
}

impl Value {
    /// The value as a float: a plain number (`D` exponents allowed), or a string that holds one.
    #[must_use]
    pub fn float(&self) -> Option<f64> {
        match self {
            Value::Text(s) => s.trim().parse().ok(),
            Value::Plain(s) => s.replace('D', "E").parse().ok(),
        }
    }

    /// The value as a whole number, from a plain number or a string that holds one.
    #[must_use]
    pub fn whole(&self) -> Option<u64> {
        match self {
            Value::Text(s) | Value::Plain(s) => s.trim().parse().ok(),
        }
    }
}

/// The keywords of one header, the first value of a keyword kept.
pub type Header = HashMap<String, Value>;

const BLOCK: usize = 2880;
const CARD: usize = 80;

fn value(text: &str) -> Value {
    let text = text.trim();
    if let Some(rest) = text.strip_prefix('\'') {
        let (mut out, mut chars) = (String::new(), rest.chars().peekable());
        while let Some(c) = chars.next() {
            if c == '\'' {
                if chars.peek() != Some(&'\'') {
                    break;
                }
                chars.next();
            }
            out.push(c);
        }
        return Value::Text(out.trim_end().to_string());
    }
    Value::Plain(text.split_once('/').map_or(text, |(v, _)| v).trim().to_string())
}

/// One header at `at`: its keywords and the offset after the block of its END card.
pub fn header(raw: &[u8], mut at: usize) -> Option<(Header, usize)> {
    let mut words = Header::new();
    loop {
        let block = raw.get(at..at + BLOCK)?;
        at += BLOCK;
        for card in block.chunks(CARD) {
            // a byte outside ASCII becomes `?`: one byte for one, so the columns of the card stay in place
            let card: String = card.iter().map(|&b| if b.is_ascii() { char::from(b) } else { '?' }).collect();
            let key = card[..8].trim();
            if key == "END" {
                return Some((words, at));
            }
            if &card[8..10] == "= " {
                words.entry(key.to_string()).or_insert_with(|| value(&card[10..]));
            }
        }
    }
}

fn whole(h: &Header, key: &str) -> Option<usize> {
    match h.get(key)? {
        Value::Plain(s) => s.parse().ok(),
        Value::Text(_) => None,
    }
}

/// The primary header and the numeric columns (one value per row) of the first binary table, by name; `None` when
/// the file is not one this job reads.
#[must_use]
pub fn read(raw: &[u8]) -> Option<(Header, HashMap<String, Vec<f64>>)> {
    let (primary, mut at) = header(raw, 0)?;
    if primary.get("SIMPLE") != Some(&Value::Plain("T".into())) {
        return None;
    }
    let axes = if primary.contains_key("NAXIS") { whole(&primary, "NAXIS")? } else { 0 };
    let mut size = 0usize;
    if axes > 0 {
        let bitpix = match primary.get("BITPIX") {
            None => 1,
            Some(Value::Plain(s)) => usize::try_from(s.parse::<i64>().ok()?.unsigned_abs()).ok()? / 8,
            Some(Value::Text(_)) => return None,
        };
        size = bitpix;
        for i in 1..=axes {
            size = size.checked_mul(whole(&primary, &format!("NAXIS{i}")).unwrap_or(0))?;
        }
    }
    at = at.checked_add(size.div_ceil(BLOCK) * BLOCK)?;
    let (table, at) = header(raw, at)?;
    if table.get("XTENSION") != Some(&Value::Text("BINTABLE".into())) {
        return None;
    }
    let (width, rows, fields) = (whole(&table, "NAXIS1")?, whole(&table, "NAXIS2")?, whole(&table, "TFIELDS")?);
    if width == 0 {
        return None;
    }
    let data = raw.get(at..at.checked_add(width.checked_mul(rows)?)?)?;
    let mut columns = HashMap::new();
    let mut offset = 0usize;
    for i in 1..=fields {
        let Value::Text(form) = table.get(&format!("TFORM{i}"))? else { return None };
        let form = form.trim();
        let code = form.chars().last()?;
        let digits = &form[..form.len() - code.len_utf8()];
        if !digits.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        let repeat: usize = if digits.is_empty() { 1 } else { digits.parse().ok()? };
        let size = match code {
            'L' | 'B' | 'A' => 1,
            'I' => 2,
            'J' | 'E' => 4,
            'K' | 'D' => 8,
            _ => return None,
        };
        let name = match table.get(&format!("TTYPE{i}")) {
            Some(Value::Text(s)) => s.trim().to_string(),
            _ => String::new(),
        };
        if repeat == 1 && matches!(code, 'I' | 'J' | 'K' | 'E' | 'D') && !columns.contains_key(&name) {
            if offset + size > width {
                return None;
            }
            let column: Vec<f64> = data
                .chunks(width)
                .map(|row| {
                    let b = &row[offset..offset + size];
                    match code {
                        'I' => f64::from(i16::from_be_bytes([b[0], b[1]])),
                        'J' => f64::from(i32::from_be_bytes([b[0], b[1], b[2], b[3]])),
                        // the cast rounds to nearest, as a C cast of the reference does on every platform it runs on
                        'K' => i64::from_be_bytes(b.try_into().unwrap_or_default()) as f64,
                        'E' => f64::from(f32::from_be_bytes([b[0], b[1], b[2], b[3]])),
                        _ => f64::from_be_bytes(b.try_into().unwrap_or_default()),
                    }
                })
                .collect();
            columns.insert(name, column);
        }
        offset = offset.checked_add(repeat.checked_mul(size)?)?;
    }
    (offset == width).then_some((primary, columns))
}
