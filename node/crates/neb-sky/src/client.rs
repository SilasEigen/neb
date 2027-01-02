//! The miner side of the transport (`spec/sky-search.md` section 10): ask the batch server for a batch, run the
//! search, post the result. Plain HTTP over the standard library; nothing secret travels and the server checks
//! every result.

use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use crate::{archive, images};

/// Longest reply read from the server.
const MOST_BYTES: u64 = 64 << 20;
/// Seconds between two tries when the server has no batch or does not answer.
const WAIT: u64 = 60;

/// Where the batches come from and what the miner says of itself. The three text fields are optional.
#[derive(Clone, Debug, Default)]
pub struct Config {
    /// The batch server, `http://host:port`.
    pub url: String,
    /// Name and version of the mining software.
    pub software: String,
    /// Model of the card or processor.
    pub device: String,
    /// A NEB address.
    pub address: String,
    /// Threads that run the search.
    pub threads: usize,
    /// Take batches of version 3: strips of full-frame images, hundreds of megabytes to download each. On unless
    /// `--sky-light` is given.
    pub images: bool,
    /// Take batches of version 4: stacks of images searched for moving objects, minutes of every search thread
    /// each. Off unless `--sky-moving` is given.
    pub moving: bool,
}

/// Counters of a running worker.
#[derive(Debug, Default)]
pub struct Stats {
    /// Results the server took.
    pub batches: AtomicU64,
    /// Light curves in those results.
    pub curves: AtomicU64,
    /// Results the server refused.
    pub refused: AtomicU64,
    /// Requests that failed.
    pub errors: AtomicU64,
    /// Unix time before which no strip of images is asked for: the last one did not match the archive.
    pub images_after: AtomicU64,
}

/// How long strips of images are left aside after one that did not match the archive.
const IMAGES_ASIDE: u64 = 1800;

fn now() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

/// Why a request failed.
#[derive(Debug)]
#[non_exhaustive]
pub enum Error {
    /// The address is not `http://host[:port]`.
    Url(String),
    /// The connection failed or the reply was cut.
    Io(std::io::Error),
    /// The reply is not an HTTP reply.
    Reply,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Url(u) => write!(f, "the sky server address must be http://host:port, got {u}"),
            Error::Io(e) => write!(f, "sky server: {e}"),
            Error::Reply => f.write_str("the sky server sent a reply that is not HTTP"),
        }
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

/// `host:port` and the path prefix of an `http://` address.
fn split(url: &str) -> Result<(String, String), Error> {
    let rest = url.strip_prefix("http://").ok_or_else(|| Error::Url(url.to_string()))?;
    let (host, prefix) = rest.split_once('/').map_or((rest, ""), |(h, p)| (h, p.trim_end_matches('/')));
    if host.is_empty() {
        return Err(Error::Url(url.to_string()));
    }
    let host = if host.contains(':') { host.to_string() } else { format!("{host}:80") };
    Ok((host, if prefix.is_empty() { String::new() } else { format!("/{prefix}") }))
}

/// A query value with every byte outside letters, digits, `-`, `.`, `_` and `~` percent-encoded.
fn encode(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for b in value.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'.' | b'_' | b'~') {
            out.push(char::from(b));
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

/// Sends `head` and `body` to `host` and reads the reply until the server closes: the status code, the headers and
/// the body.
fn exchange(host: &str, head: &str, body: &[u8]) -> Result<(u16, String, Vec<u8>), Error> {
    let addr = host.to_socket_addrs()?.next().ok_or_else(|| Error::Url(host.to_string()))?;
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_secs(20))?;
    stream.set_read_timeout(Some(Duration::from_secs(120)))?;
    stream.set_write_timeout(Some(Duration::from_secs(120)))?;
    stream.write_all(head.as_bytes())?;
    stream.write_all(body)?;
    let mut reply = Vec::new();
    stream.take(MOST_BYTES).read_to_end(&mut reply)?;
    let end = reply.windows(4).position(|w| w == b"\r\n\r\n").ok_or(Error::Reply)?;
    let headers = String::from_utf8_lossy(&reply[..end]).to_string();
    let status = headers.split(' ').nth(1).and_then(|s| s.parse().ok()).ok_or(Error::Reply)?;
    Ok((status, headers, reply.split_off(end + 4)))
}

/// One request to the batch server; the status code and the body of the reply.
fn request(config: &Config, method: &str, route: &str, body: &[u8]) -> Result<(u16, Vec<u8>), Error> {
    let (host, prefix) = split(&config.url)?;
    let query = format!(
        "software={}&device={}&address={}",
        encode(&config.software),
        encode(&config.device),
        encode(&config.address)
    );
    let head = format!(
        "{method} {prefix}{route}?{query} HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\nContent-Length: {}\r\n\r\n",
        body.len()
    );
    let (status, _, reply) = exchange(&host, &head, body)?;
    Ok((status, reply))
}

/// One light curve file from the public archive (`spec/sky-search.md` section 15): `None` when the archive answers
/// 404. Nothing about the miner is sent. A reply cut short, or any other status, is an error, tried three times.
fn download(key: &str) -> Result<archive::Fetched, Error> {
    let head = format!(
        "GET /{key} HTTP/1.1\r\nHost: {}\r\nUser-Agent: neb-sky\r\nConnection: close\r\n\r\n",
        archive::ARCHIVE_HOST
    );
    let mut last = Error::Reply;
    for attempt in 0..3 {
        if attempt > 0 {
            thread::sleep(Duration::from_secs(5));
        }
        match exchange(&format!("{}:80", archive::ARCHIVE_HOST), &head, &[]) {
            Ok((404, _, _)) => return Ok(None),
            Ok((200, headers, body)) => {
                let length = headers
                    .lines()
                    .find_map(|l| l.split_once(':').filter(|(k, _)| k.eq_ignore_ascii_case("content-length")))
                    .and_then(|(_, v)| v.trim().parse::<usize>().ok());
                if length == Some(body.len()) {
                    return Ok(Some(body));
                }
                last = Error::Reply;
            }
            Ok(_) => last = Error::Reply,
            Err(e) => last = e,
        }
    }
    Err(last)
}

/// The body of a reply sent in chunks, or `None` when the last chunk is missing: a reply cut short is never taken.
fn dechunk(raw: &[u8]) -> Option<Vec<u8>> {
    let (mut out, mut at) = (Vec::new(), 0);
    loop {
        let line = raw.get(at..)?.windows(2).position(|w| w == b"\r\n")?;
        let size_text = std::str::from_utf8(&raw[at..at + line]).ok()?;
        let size = usize::from_str_radix(size_text.split(';').next()?.trim(), 16).ok()?;
        at += line + 2;
        if size == 0 {
            return Some(out);
        }
        out.extend_from_slice(raw.get(at..at + size)?);
        at += size + 2;
    }
}

/// The public archive, for batches of version 3: byte ranges and listings over plain HTTP, each read tried six
/// times with a growing wait. Nothing about the miner is sent.
struct Archive;

impl Archive {
    fn get(path: &str, range: Option<(usize, usize)>) -> Result<(u16, Vec<u8>), Error> {
        let extra = range.map_or_else(String::new, |(a, b)| format!("Range: bytes={a}-{b}\r\n"));
        let head = format!(
            "GET {path} HTTP/1.1\r\nHost: {}\r\nUser-Agent: neb-sky\r\n{extra}Connection: close\r\n\r\n",
            archive::ARCHIVE_HOST
        );
        let mut last = Error::Reply;
        for attempt in 0..6u64 {
            if attempt > 0 {
                thread::sleep(Duration::from_secs(1 + 2 * attempt));
            }
            match exchange(&format!("{}:80", archive::ARCHIVE_HOST), &head, &[]) {
                Ok((status, headers, body)) => {
                    let field = |name: &str| {
                        headers
                            .lines()
                            .find_map(|l| l.split_once(':').filter(|(k, _)| k.eq_ignore_ascii_case(name)))
                            .map(|(_, v)| v.trim().to_ascii_lowercase())
                    };
                    let whole = if field("transfer-encoding").as_deref() == Some("chunked") {
                        dechunk(&body)
                    } else {
                        field("content-length")
                            .and_then(|v| v.parse::<usize>().ok())
                            .filter(|&n| n == body.len())
                            .map(|_| body)
                    };
                    if let (Some(body), true) = (whole, status == 200 || status == 206) {
                        return Ok((status, body));
                    }
                    last = Error::Reply;
                }
                Err(e) => last = e,
            }
        }
        Err(last)
    }
}

impl images::Source for Archive {
    type Error = Error;

    fn range(&self, key: &str, a: usize, b: usize, short: bool) -> Result<Vec<u8>, Error> {
        let (status, body) = Archive::get(&format!("/{key}"), Some((a, b)))?;
        let want = b - a + 1;
        if status == 206 && (body.len() == want || (short && !body.is_empty() && body.len() < want)) {
            Ok(body)
        } else {
            Err(Error::Reply)
        }
    }

    fn list(&self, prefix: &str, dirs: bool) -> Result<Vec<String>, Error> {
        let (mut out, mut token) = (Vec::new(), None::<String>);
        loop {
            let mut path = format!("/?list-type=2&prefix={}", encode(prefix));
            if dirs {
                path.push_str("&delimiter=%2F");
            }
            if let Some(t) = &token {
                path.push_str(&format!("&continuation-token={}", encode(t)));
            }
            let (_, body) = Archive::get(&path, None)?;
            let text = String::from_utf8_lossy(&body);
            let tag = if dirs { "Prefix" } else { "Key" };
            let (open, close) = (format!("<{tag}>"), format!("</{tag}>"));
            for part in text.split(&open).skip(1) {
                if let Some((v, _)) = part.split_once(&close)
                    && v != prefix
                {
                    out.push(v.to_string());
                }
            }
            token = text
                .split_once("<NextContinuationToken>")
                .and_then(|(_, r)| r.split_once("</NextContinuationToken>"))
                .map(|(t, _)| t.replace("&amp;", "&"));
            if token.is_none() {
                return Ok(out);
            }
        }
    }
}

/// One round: a batch asked, searched and posted. A batch of version 5, then one of version 2 (lists of files the
/// miner reads from the archive) are asked for first; a server without them gets asked for a batch of version 1.
/// `Ok(true)` when the server had a batch.
///
/// # Errors
/// When a request fails, or a file of the archive could not be read: no result is sent then. A result the server
/// refuses is counted, not an error.
pub fn round(config: &Config, stats: &Stats) -> Result<bool, Error> {
    if config.moving {
        let (status, raw) = request(config, "GET", "/sky/v4/batch", &[])?;
        if status == 200 {
            let result = crate::moving::run(&raw, config.threads).map_err(|_| Error::Reply)?;
            return post(config, stats, "/sky/v4/result", &result);
        }
    }
    if config.images && now() >= stats.images_after.load(Ordering::Relaxed) {
        let (status, raw) = request(config, "GET", "/sky/v3/batch", &[])?;
        if status == 200 {
            match images::run_strip(&raw, &Archive, config.threads.max(8)) {
                Ok(result) => return post(config, stats, "/sky/v3/result", &result),
                Err(images::StripError::Read(e)) => return Err(e),
                // the strip does not match the archive, and the server would hand it out again: strips are left
                // aside for a while and the round goes on with another kind of batch
                Err(_) => stats.images_after.store(now() + IMAGES_ASIDE, Ordering::Relaxed),
            }
        }
    }
    for (job, batch, result) in
        [(&archive::PULSES, "/sky/v5/batch", "/sky/v5/result"), (&archive::DIPS, "/sky/v2/batch", "/sky/v2/result")]
    {
        let (status, raw) = request(config, "GET", batch, &[])?;
        if status == 200 {
            let found = job.run_list(&raw, config.threads, &download).ok_or(Error::Reply)??;
            return post(config, stats, result, &found);
        }
    }
    let (status, raw) = request(config, "GET", "/sky/v1/batch", &[])?;
    if status != 200 {
        return Ok(false);
    }
    let result = crate::run_threads(&raw, config.threads).map_err(|_| Error::Reply)?;
    post(config, stats, "/sky/v1/result", &result)
}

/// Posts a result and counts what the server said of it.
fn post(config: &Config, stats: &Stats, route: &str, result: &[u8]) -> Result<bool, Error> {
    let (status, _) = request(config, "POST", route, result)?;
    if status == 200 {
        stats.batches.fetch_add(1, Ordering::Relaxed);
        // a result of version 4 counts pairs of speeds there, not light curves
        let count = result
            .get(40..44)
            .filter(|_| route != "/sky/v4/result")
            .map_or(0, |c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
        stats.curves.fetch_add(u64::from(count), Ordering::Relaxed);
    } else if status != 409 {
        stats.refused.fetch_add(1, Ordering::Relaxed); // 409: the batch was settled while this miner searched it
    }
    Ok(true)
}

/// Starts a thread that runs rounds until `stop` is set. It waits a minute when the server has no batch or does
/// not answer: a server that is away never slows mining down.
pub fn spawn(config: Config, stop: Arc<AtomicBool>) -> (JoinHandle<()>, Arc<Stats>) {
    let stats = Arc::new(Stats::default());
    let shared = stats.clone();
    let handle = thread::spawn(move || {
        while !stop.load(Ordering::Relaxed) {
            let busy = round(&config, &shared).unwrap_or_else(|_| {
                shared.errors.fetch_add(1, Ordering::Relaxed);
                false
            });
            for _ in 0..if busy { 0 } else { WAIT } {
                if stop.load(Ordering::Relaxed) {
                    return;
                }
                thread::sleep(Duration::from_secs(1));
            }
        }
    });
    (handle, stats)
}

/// The options of the sky search on a command line: `--sky URL`, `--sky-threads N`, `--sky-address ADDRESS` and
/// `--sky-device TEXT`.
#[derive(Clone, Debug, Default)]
pub struct Options {
    url: Option<String>,
    threads: usize,
    address: String,
    device: Option<String>,
    light: bool,
    moving: bool,
}

impl Options {
    /// Takes one option without a value: `true` for `--sky-light`, which leaves out the batches of version 3 (strips
    /// of full-frame images, hundreds of megabytes each) for a small connection, and for `--sky-moving`, which takes
    /// the batches of version 4 (stacks of images searched for moving objects).
    pub fn take_flag(&mut self, flag: &str) -> bool {
        self.light |= flag == "--sky-light";
        self.moving |= flag == "--sky-moving";
        matches!(flag, "--sky-light" | "--sky-moving")
    }

    /// Takes one option and its value: `true` when it is a valid option of the sky search.
    pub fn take(&mut self, flag: &str, value: &str) -> bool {
        match flag {
            "--sky" => self.url = Some(value.to_string()),
            "--sky-address" => self.address = value.to_string(),
            "--sky-device" => self.device = Some(value.to_string()),
            "--sky-threads" => match value.parse::<usize>() {
                Ok(n) if n > 0 => self.threads = n,
                _ => return false,
            },
            _ => return false,
        }
        true
    }

    /// The settings of the worker, or `None` when `--sky` was not given. `device` is what the server is told when
    /// `--sky-device` is absent, `threads` how many threads search when `--sky-threads` is absent.
    ///
    /// # Errors
    /// When the address is not `http://host[:port]`.
    pub fn config(self, software: &str, device: &str, threads: usize) -> Result<Option<Config>, Error> {
        let Some(url) = self.url else { return Ok(None) };
        split(&url)?;
        Ok(Some(Config {
            url,
            software: software.to_string(),
            device: self.device.unwrap_or_else(|| device.to_string()),
            address: self.address,
            threads: if self.threads > 0 { self.threads } else { threads.max(1) },
            images: !self.light,
            moving: self.moving,
        }))
    }

    /// Starts the worker when `--sky` was given; one thread unless `--sky-threads` says otherwise.
    ///
    /// # Errors
    /// When the address is not `http://host[:port]`.
    pub fn start(self, software: &str, device: &str, stop: Arc<AtomicBool>) -> Result<Option<Arc<Stats>>, Error> {
        Ok(self.config(software, device, 1)?.map(|config| spawn(config, stop).1))
    }
}

/// One line for the status output of a miner.
#[must_use]
pub fn status(stats: &Stats) -> String {
    format!(
        "sky search: {} light curves in {} batches, {} refused, {} failed requests",
        stats.curves.load(Ordering::Relaxed),
        stats.batches.load(Ordering::Relaxed),
        stats.refused.load(Ordering::Relaxed),
        stats.errors.load(Ordering::Relaxed)
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;

    #[test]
    fn options_make_a_config() {
        let mut o = Options::default();
        assert!(o.clone().config("s", "d", 3).unwrap().is_none(), "without --sky there is no worker");
        assert!(o.take("--sky", "http://sky.example:8787") && o.take("--sky-address", "neb1abc"));
        assert!(!o.take("--sky-threads", "0") && !o.take("--sky-threads", "x") && !o.take("--other", "1"));
        let c = o.clone().config("neb-sky 1", "x86_64", 3).unwrap().unwrap();
        assert_eq!((c.threads, c.device.as_str(), c.address.as_str()), (3, "x86_64", "neb1abc"));
        assert!(o.take("--sky-threads", "5") && o.take("--sky-device", "card 1"));
        let c = o.clone().config("neb-sky 1", "x86_64", 3).unwrap().unwrap();
        assert_eq!((c.threads, c.device.as_str(), c.images), (5, "card 1", true));
        assert!(!o.take_flag("--sky-images") && o.take_flag("--sky-light"));
        let c = o.clone().config("neb-sky 1", "x86_64", 3).unwrap().unwrap();
        assert!(!c.images && !c.moving, "--sky-light leaves the images out, and the stacks stay off");
        assert!(o.take_flag("--sky-moving") && o.config("neb-sky 1", "x86_64", 3).unwrap().unwrap().moving);
        let mut bad = Options::default();
        assert!(bad.take("--sky", "https://sky.example"));
        assert!(bad.config("s", "d", 1).is_err());
    }

    #[test]
    fn chunks() {
        assert_eq!(dechunk(b"3\r\nabc\r\n2;x=1\r\nde\r\n0\r\n\r\n").as_deref(), Some(&b"abcde"[..]));
        assert_eq!(dechunk(b"3\r\nabc\r\n"), None, "no last chunk: cut short");
        assert_eq!(dechunk(b"zz\r\n"), None);
    }

    #[test]
    fn splits_addresses() {
        assert_eq!(split("http://sky.example:8787").unwrap(), ("sky.example:8787".into(), String::new()));
        assert_eq!(split("http://sky.example/api/").unwrap(), ("sky.example:80".into(), "/api".into()));
        assert!(split("https://sky.example").is_err());
        assert!(split("http://").is_err());
        assert_eq!(encode("neb miner/1.0 \u{b5}"), "neb%20miner%2F1.0%20%C2%B5");
    }

    /// A server of four requests: no batch of version 5 or 2 (404), one batch of version 1, then keeps what is
    /// posted.
    #[test]
    fn asks_searches_and_posts() {
        let mut batch = b"NEBS\x01\0\0\0\x02\0\0\0".to_vec();
        for n in [40u16, 0] {
            batch.extend_from_slice(&n.to_le_bytes());
            batch.extend((0..n).map(|i| if i % 9 < 2 { 0xB0 } else { 3 }));
        }
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let served = batch.clone();
        let server = thread::spawn(move || {
            let mut posted = Vec::new();
            for (i, stream) in listener.incoming().take(4).enumerate() {
                let mut stream = stream.unwrap();
                let mut seen = Vec::new();
                let mut buf = [0u8; 4096];
                // read the head, then the body its content-length announces
                let (end, length) = loop {
                    let n = stream.read(&mut buf).unwrap();
                    seen.extend_from_slice(&buf[..n]);
                    if let Some(end) = seen.windows(4).position(|w| w == b"\r\n\r\n") {
                        let head = String::from_utf8_lossy(&seen[..end]).to_string();
                        let length: usize = head
                            .split("Content-Length: ")
                            .nth(1)
                            .unwrap()
                            .split("\r\n")
                            .next()
                            .unwrap()
                            .parse()
                            .unwrap();
                        break (end + 4, length);
                    }
                };
                while seen.len() < end + length {
                    let n = stream.read(&mut buf).unwrap();
                    seen.extend_from_slice(&buf[..n]);
                }
                let head = String::from_utf8_lossy(&seen[..end]).to_string();
                assert!(head.contains("device=card%201"), "{head}");
                assert_eq!(head.contains("/sky/v5/batch"), i == 0, "{head}");
                assert_eq!(head.contains("/sky/v2/batch"), i == 1, "{head}");
                let (code, body) = match i {
                    0 | 1 => (404, Vec::new()),
                    2 => (200, served.clone()),
                    _ => (200, b"ok".to_vec()),
                };
                posted = seen.split_off(end);
                stream
                    .write_all(format!("HTTP/1.0 {code} X\r\nContent-Length: {}\r\n\r\n", body.len()).as_bytes())
                    .unwrap();
                stream.write_all(&body).unwrap();
            }
            posted
        });
        let config = Config { url, device: "card 1".into(), threads: 2, images: false, ..Config::default() };
        let stats = Stats::default();
        assert!(round(&config, &stats).unwrap());
        assert_eq!(server.join().unwrap(), crate::run(&batch).unwrap());
        assert_eq!((stats.batches.load(Ordering::Relaxed), stats.curves.load(Ordering::Relaxed)), (1, 2));
    }

    /// A strip that does not match what the miner reads: strips are left aside and the round takes another batch.
    #[test]
    fn a_strip_that_does_not_match_leaves_the_round_going() {
        let mut batch = b"NEBS\x01\0\0\0\x02\0\0\0".to_vec();
        for n in [40u16, 0] {
            batch.extend_from_slice(&n.to_le_bytes());
            batch.extend((0..n).map(|i| if i % 9 < 2 { 0xB0 } else { 3 }));
        }
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let served = batch.clone();
        let server = thread::spawn(move || {
            let mut routes = Vec::new();
            for stream in listener.incoming().take(5) {
                let mut stream = stream.unwrap();
                let mut seen = Vec::new();
                let mut buf = [0u8; 4096];
                let (end, length) = loop {
                    let n = stream.read(&mut buf).unwrap();
                    seen.extend_from_slice(&buf[..n]);
                    if let Some(end) = seen.windows(4).position(|w| w == b"\r\n\r\n") {
                        let head = String::from_utf8_lossy(&seen[..end]).to_string();
                        let length: usize = head
                            .split("Content-Length: ")
                            .nth(1)
                            .unwrap()
                            .split("\r\n")
                            .next()
                            .unwrap()
                            .parse()
                            .unwrap();
                        break (end + 4, length);
                    }
                };
                while seen.len() < end + length {
                    let n = stream.read(&mut buf).unwrap();
                    seen.extend_from_slice(&buf[..n]);
                }
                let head = String::from_utf8_lossy(&seen[..end]).to_string();
                let route = head.split(' ').nth(1).unwrap().split('?').next().unwrap().to_string();
                let (code, body) = match route.as_str() {
                    "/sky/v3/batch" => (200, b"not a strip".to_vec()),
                    "/sky/v5/batch" | "/sky/v2/batch" => (404, Vec::new()),
                    "/sky/v1/batch" => (200, served.clone()),
                    _ => (200, b"ok".to_vec()),
                };
                routes.push(route);
                stream
                    .write_all(format!("HTTP/1.0 {code} X\r\nContent-Length: {}\r\n\r\n", body.len()).as_bytes())
                    .unwrap();
                stream.write_all(&body).unwrap();
            }
            routes
        });
        let config = Config { url, threads: 2, images: true, ..Config::default() };
        let stats = Stats::default();
        assert!(round(&config, &stats).unwrap());
        assert_eq!(
            server.join().unwrap(),
            ["/sky/v3/batch", "/sky/v5/batch", "/sky/v2/batch", "/sky/v1/batch", "/sky/v1/result"]
        );
        assert!(stats.images_after.load(Ordering::Relaxed) > now());
        assert_eq!(stats.batches.load(Ordering::Relaxed), 1);
    }
}
