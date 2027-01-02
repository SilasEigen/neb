# NEB sky search job, version 1 (draft)

## 1. Scope

This document specifies a job that mining software can run next to mining: a search for repeating dips in the
light curves of stars. It is not part of the consensus rules. Nothing changes in the node, in the pool protocol
(`spec/pool.md`) or in a block, and a miner that ignores this document mines as before.

The job is defined in integers only, so every implementation, on any processor or card, returns the same bytes for
the same batch. A server can then compare the results of two miners that do not know each other.

Sections 3 to 8 (the light curve, the computation, the two file formats) are implemented by a Python reference
and a Rust crate that agree on the shared vectors (section 11). Section 10, the transport, is not final: no batch
server is public yet.

## 2. Roles

```
batch server                                   miners
  light curves from a public archive
  -> one int8 per hour (section 3)
  -> batch file (section 7) ---------------->  box search (sections 4 to 6)
  <- result file (section 8) ----------------  32 entries per light curve
  compares two results of the same batch,
  checks the kept signals on the pixels
```

The server does everything that needs floating point or a catalog: it reads the archive, removes the slow trend
of each light curve, turns it into integers, and after the search it runs the tests that tell which star dims
(`science/tess-faint`). The miners do the part that costs the most arithmetic: the box search over every trial
period.

## 3. The light curve

A light curve is a row of `n` slots, `0 <= n <= 2048`. Slot `i` covers one hour: hour `i` after the first
measurement. Each slot is one signed byte `x[i]`:

- `-128`: no data in that hour;
- `-127` to `127`: the flux of that hour in sixteenths of the light curve's scatter, where 0 is the level of the
  star. A dip is negative. Deeper values are clamped to `-127`.

The job does not cover how the server gets these values, and a miner never needs to know.
`science/sky-search/prepare.py` shows what the reference server does: the flux divided by a running median of one
day, flares and the edges of gaps dropped, the median of each hour, divided by the robust scatter of those medians
and multiplied by 16.

## 4. Constants

| Name | Value | Meaning |
|---|---|---|
| `UNIT` | 4096 | time units in one slot (one hour) |
| `BIN` | 1024 | time units in one phase bin (a quarter of an hour) |
| `WIDTHS` | 4, 6, 8, 12, 16, 24 | box widths in phase bins: 1, 1.5, 2, 3, 4 and 6 hours |
| `P_MIN` | 49,152 | shortest trial period, in time units (half a day) |
| `P_MAX` | 884,736 | longest trial period (nine days) |
| `GROUP` | 64 | consecutive trial periods that compete for one entry |
| `KEEP` | 32 | entries returned per light curve |
| `MIN_IN` | 3 | fewest slots inside a box, and outside it |
| `MAX_SLOTS` | 2048 | longest light curve |

The trial periods are `p[0] = P_MIN` and `p[k+1] = p[k] + floor(p[k] / 8192)`, as long as `p[k] <= P_MAX`. There are
24,343 of them. The last one is 884,652.

## 5. The score of a box

All values are integers, and `div` and `mod` are the floor division and its remainder on non-negative numbers.

Let `V` be the slots with data (`x[i] != -128`), `n` their count and `T` the sum of their values.

For a trial period `p`, the number of phase bins is `m = (p + BIN - 1) div BIN`, and the phase bin of slot `i` is

```
bin(i) = ((i * UNIT + UNIT div 2) mod p) div BIN
```

By design, the last phase bin is narrower than the others when `BIN` does not divide `p`.

A box is a period `p`, a start `a` with `0 <= a < m`, and a width index `w` with `q = WIDTHS[w]`. It holds the
phase bins `a, a+1, ..., a+q-1`, each taken `mod m`. Let `s` be the sum of `x[i]` and `r` the count, over the
slots `i` of `V` whose phase bin is in the box. Then

```
d = r * T - n * s
score = (d * d) div (r * (n - r))     when d > 0, r >= MIN_IN and n - r >= MIN_IN
score = 0                             otherwise
```

`d` is positive when the mean inside the box is below the mean of the light curve: a dip. With `n <= 2048`,
`|d| <= 254 * n * r`, so `d * d` stays below `2^63`: signed 64-bit arithmetic is enough everywhere.

The score is `n^2` times the usual statistic of a box least squares search, so it orders the boxes of one light
curve. Scores of two light curves with different `n` cannot be compared directly.

## 6. The entries of a light curve

1. A light curve with `n < 2 * MIN_IN` has no box: its 32 entries are zero.
2. For each trial period, the best box is the one with the highest score. Ties go to the lower width index, then
   to the lower start.
3. The trial periods are taken in groups of `GROUP` in order: periods 0 to 63, 64 to 127, and so on. The last
   group is shorter. The winner of a group is the best box of its periods with the highest score. Ties go to the
   shorter period.
4. The winners are sorted by score, highest first. Ties go to the group of shorter periods. The first `KEEP`
   are the entries.
5. An entry with a score of zero is written as zeros: score, period, start and width index all zero.

Groups keep one strong signal from filling the result with its own neighbors in period. Its harmonics still take
entries of their own.

## 7. The batch file

Little-endian, no padding.

| Bytes | Field |
|---|---|
| 4 | `NEBS` |
| 2 | version, 1 |
| 2 | zero |
| 4 | number of light curves |
| then, for each light curve | |
| 2 | `n`, at most 2048 |
| `n` | the slots, one signed byte each |

A reader rejects the whole file when the magic or the version is different, a length is above 2048, a light curve
runs past the end of the file, or bytes follow the last light curve. A reader does not look at the two zero bytes
of the header.

The batch hash is the BLAKE3 hash (32 bytes) of the file.

## 8. The result file

Little-endian, no padding.

| Bytes | Field |
|---|---|
| 4 | `NEBR` |
| 2 | version, 1 |
| 2 | zero |
| 32 | batch hash |
| 4 | number of light curves |
| then, for each light curve in the order of the batch, 32 entries of 16 bytes | |
| 8 | score |
| 4 | period, in time units |
| 2 | start, in phase bins |
| 1 | width index, 0 to 5 |
| 1 | zero |

The file is `44 + 512 * count` bytes. Two correct implementations return the same file, byte for byte.

## 9. How the server checks results

- For a few light curves of each batch, the server computes the entries itself before the batch leaves. A result
  that differs on one of them is refused. A miner cannot tell those light curves from the others.
- The server checks a few entries of each result one by one, in one pass over the light curve each (`slow_score`
  in the reference).
- Each batch goes to at least two miners. When two of them return the same file, the batch is agreed. When two
  files differ, the server runs the search itself and drops the wrong one.

Some light curves of a batch are real ones with the flux flipped. They measure what noise alone gives, and a
miner cannot tell them apart either.

Once a batch is agreed, the server runs the detection tests of `science/tess-faint` on the slots of each light
curve. The pixel test needs about 10 MB of images for each signal, so the server queues the strong signals and
runs it for the strongest first, at a pace the operator sets (`science/sky-search/sift.py`).

## 10. Transport (not final)

`science/sky-search/batch_server.py` is the batch server. These paths may still change.

| Request | Reply |
|---|---|
| `GET /sky/v1/batch` | 200 and a batch file, or 204 when there is no batch for this miner |
| `POST /sky/v1/result`, the result file as the body | 200 when the result is taken |
| `GET /sky/v1/status` | 200 and the counters of the server, in JSON |
| `GET /sky/v1/signals` | 200 and the counts of each step with the signals the pixel test decided, in JSON; under `moving`, the counts of the stacks and the strongest path of each agreed stack at 7 sigmas or more, a candidate |

A refused request gets one of these codes:

| Code | Meaning |
|---|---|
| 404 | unknown path, or a result for a batch the server does not have |
| 409 | the batch was settled while the miner searched it; nothing is counted against the miner |
| 413 | a body that is not the size of a result file |
| 422 | a result that fails a check of section 9; the body says which |
| 429 | more than 30 requests in a minute from one network address |
| 403 | five refused results in a day |

Both miner requests take three optional text fields in the query string, 64 characters at most each: `software`
(the name and version of the mining software), `device` (the model of the card or processor) and `address` (a NEB
address). None of them changes the result file. The server tells miners apart by the address, or by the network
address when none is given, and never hands the same batch twice to one miner.

Miners speak plain HTTP, as they speak plain TCP to a pool: nothing secret travels, and the server checks every
result. The server can also speak HTTPS (`--cert`, `--key`) or sit behind a proxy (`--behind-proxy`).

This protocol does not interrupt mining: the software decides when to run a batch, and the server never talks to
a pool.

## 11. Reference and vectors

- `science/sky-search/sky_ref.py`: the Python reference. `python sky_ref.py BATCH RESULT` writes the result file
  of a batch file, `python sky_ref.py --check` runs its self-check.
- `node/crates/neb-sky`: the same job in Rust, written the plain way, one period after the other, and the miner
  side of the transport (`client`). Its example `run` writes the result file of a batch file.
- `neb-sky`, the program of that crate, runs the search next to any miner and does not mine.
  `neb-sky --sky http://HOST:PORT` takes batches until it is stopped. `--sky-threads N` sets the search threads,
  `--sky-address ADDRESS` gives the server a NEB address, `--sky-device TEXT` names the cards or the processor, and
  `--once` stops when the server has no batch left. `--sky-light` leaves out the batches made from full-frame images,
  and `--sky-moving` takes the batches of version 4 (section 25). The batches of version 5 (section 29) need no option.
- `neb-miner-cpu` and `neb-miner-gpu` take the same `--sky` options and run the search inside the miner. The search
  stays off until you pass `--sky`. In both miners it runs on processor threads in this version.
- `science/sky-search/batch_server.py`, `sift.py` and `sky_client.py`: the server, what it does with the entries,
  and a miner as small as it gets. `sky_client.py --engine COMMAND` runs any implementation of the job against a
  server. `science/sky-search/README.md` says how to run them.
- `vectors/sky-search.txt`: 11 light curves. The first four are real ones, TESS light curves of faint stars with
  an eclipse. The others are edge cases: noise with gaps, an empty light curve, five slots, no data at all, a
  constant, the largest values the format allows, and a dip every 24 hours that makes ties.

The vector file starts with the line `neb-sky-search-vectors 1`. Each `curve` line holds the slots of one light
curve in hexadecimal, then its 512 bytes of entries. The `batch` line holds the hash of the batch file made of
all the light curves in order, then the BLAKE3 hash of its result file.

```
cargo test --manifest-path node/Cargo.toml -p neb-sky
```

## 12. Cost

For one light curve, each trial period costs one pass over the `n` slots and one pass over the `m` phase bins
for each of the six widths: about `24,343 * (n + 6 * m)` additions in all, about `6 * 10^7` for a light curve of
27 days. Every period is independent of the others, and so is every light curve.

## 13. Reading the entries

A high score is not a detection. On real light curves, noise alone gives as many repeating dips as the stars do
(`science/tess-faint`, the flipped light curves). The entries are candidates for the tests that follow on the
server, and the pixel test sorts them.

## 14. Version 2: the miner reads the light curves

In version 1 the server downloads every light curve file and turns it into slots, which ties the pace of the
search to one server's network. In version 2 the batch names files of the public archive, and each miner
downloads and prepares them itself. The preparation (section 16) uses 64-bit floating point in a fixed order of
operations: additions, subtractions, products and quotients, which IEEE 754 rounds the same way everywhere, and
medians picked by rank. Two correct implementations return the same bytes, as in version 1. The search of the
slots is the search of sections 4 to 6.

Version 1 stays: a server can hand out both, and a miner that only knows version 1 keeps working.

## 15. The batch file of version 2

Little-endian, no padding.

| Bytes | Field |
|---|---|
| 4 | `NEBS` |
| 2 | version, 2 |
| 2 | zero |
| 4 | number of items, at most 256 |
| then, for each item | |
| 1 | flags: 0, or 1 to search the light curve with its flux flipped |
| 1 | zero |
| 2 | `k`, the length of the key |
| `k` | the key, ASCII |

A key is `mast/hlsp/tglc/s` and four digits (the sector), then `/`, then 1 to 200 characters among letters,
digits, `_`, `.`, `/` and `-`, ending in `.fits`. It never holds `..`. A reader rejects the whole file when the
magic or the version is different, there are more than 256 items, a flag is above 1, a key breaks this rule or runs
past the end of the file, or bytes follow the last item.

The file of a key is `http://stpubdata.s3.amazonaws.com/` followed by the key: the public bucket of the MAST archive,
which holds the TESS-Gaia light curves (TGLC). A miner reads nothing else and sends the archive nothing about itself.
A 404 reply is the status "missing" of section 17. Any other failure, or a reply shorter than its `Content-Length`,
is tried again, and when a file still cannot be read the miner sends no result for the batch.

## 16. From a file to slots

All values are 64-bit floats. The median of a list is its middle value after sorting, or `(a + b) / 2` of the two
middle values when the count is even. `scatter(v)` is `1.4826 * median(|v[i] - median(v)|)`.

1. The file is FITS: a primary header, then a binary table. Only header cards with `= ` in columns 9 and 10 count,
   the first card of a keyword wins, and a value is a quoted string (`''` stands for a quote, trailing spaces
   removed) or the text before `/`. From the primary header: `TICID` (a whole number, quoted or not), `RA_OBJ`,
   `DEC_OBJ` and `TESSMAG` (numbers; a `D` exponent reads as `E`). From the table: the columns `time`,
   `cal_aper_flux`, `TESS_flags` and `TGLC_flags`, each of format `D`, `E`, `I`, `J` or `K` with a repeat count of 1,
   big-endian, read as floats. Every column of the table has a format among `L`, `B`, `A`, `I`, `J`, `K`, `E` and
   `D`, with an optional repeat count, and the columns of a row add up to `NAXIS1`. A file that breaks any of this
   is "unreadable".
2. When `TESSMAG > 13.5` is false, the status is "not faint".
3. A row is kept when its time and flux are finite, both flags are 0 and the flux is above 0. Let `t` and `f` be the
   kept rows in file order and `N` their count. The status is "too few points" when `N < 2000` if `N < 2` or
   `median(t[i+1] - t[i]) < 0.0125`, and when `N < 660` otherwise (about 14 days at a cadence of 10 or 30 minutes).
4. When a time is below `t[0]`, the status is "unusable". Otherwise each `f[i]` is divided by `median(f)`.
5. The trend: `w = 1 / median(t[i+1] - t[i])`, unusable when not finite or `9 * 10^15` or more, and
   `n = max(3, floor(w) | 1)` (bitwise or; 3 when `w` is below 1).
   The flux is padded with `n div 2` copies of `f[0]` before and of `f[N-1]` after, and `trend[i]` is the median of
   the `n` padded values from position `i`. Then `flat[i] = f[i] / trend[i] - 1`, with 1 in place of a trend that
   is not above 0.
6. The cleaning keeps a row when `flat[i] < median(flat) + 4 * scatter(flat)` and the row is in no edge of a gap.
   A gap is a step `t[i+1] - t[i] > 0.3`. The runs between gaps start at `t[0]` and after each gap, and end before
   each gap and at `t[N-1]`. For a run from `a` to `b`, the edges are `a <= t < a + 1` and `b - 0.25 < t <= b`.
7. The hour of a kept row is `floor((t[i] - t[0]) * 24)`. With no kept row, or a last hour of 2048 or more, the
   status is "unusable". `m[h]` is the median of `flat` over the kept rows of hour `h`.
8. `scale` is `scatter` of the `m[h]`, or `0.0001` when that is 0. Slot `h` is
   `clamp(round(m[h] / scale * 16), -127, 127)`, rounding halves to even, for each hour with rows, and -128 for the
   hours between them. There are `last hour + 1` slots. The status is "searched".

An item with the flag 1 has its slots flipped: each slot other than -128 changes sign.

## 17. Status of a light curve

| Value | Status |
|---|---|
| 0 | searched |
| 1 | not faint |
| 2 | too few points |
| 3 | unusable |
| 4 | unreadable |
| 5 | missing from the archive |

## 18. The result file of version 2

Little-endian, no padding. The header is that of section 8 with the version 2. Then, for each item in the order of
the batch, one record:

| Bytes | Field |
|---|---|
| 1 | status (section 17) |
| 1 | zero |
| 2 | `n`, the number of slots; 0 unless the status is 0 |
| 8 | TIC number; 0 when the file is unreadable or missing |
| 8 | RA, a 64-bit float; 0 when the file is unreadable or missing |
| 8 | Dec, the same |
| 8 | TESS magnitude, the same |
| 8 | time of slot 0 (`t[0]`, in the file's days); 0 unless the status is 0 |
| 8 | `scale`; 0 unless the status is 0 |
| `n` | the slots |
| 512 | the 32 entries of section 6, as in section 8; zeros unless the status is 0 |

## 19. Checks and transport of version 2

`GET /sky/v2/batch` answers 200 and a batch of version 2, or 204, with the query fields of section 10. A result of
version 2 goes to `POST /sky/v2/result`. A server without version 2 answers 404 to the first: the miner then asks
for a batch of version 1.

The server reads the files of a few items of each batch before it leaves and keeps their records: a result that
differs on one of them is refused. It refuses entries on a light curve that was not searched, and checks a few
entries one by one on the slots the result returns (section 9). Two miners that return the same file agree on the
slots as well as on the entries. When two results differ, the server reads every file of the batch itself.

- `science/sky-search/archive.py` is the Python reference of sections 14 to 18; `python archive.py --check` runs
  its self-check without network.
- `node/crates/neb-sky` has the same in Rust (`archive`, `fits`), and `neb-sky` asks for version 2 first.
- `vectors/sky-search-archive.txt` holds four light curve files that both references build from integers (the
  generator is in each), a broken file, a missing one, the record of each item and the hash of the result file.

## 20. Version 3: the miner makes the light curves

The TESS-Gaia light curves of version 2 cover sectors 1 to 55. The full-frame images of TESS, in the same public
bucket, cover later sectors too. In version 3 a batch is a strip of rows of one camera CCD over a whole sector,
with the pixels of the faint stars in it. The miner reads only those rows of each image, measures each star in a
small aperture (section 23), and makes the slots and the entries as in version 2. A strip of 15 rows is about
150 KB per image, so a batch downloads 0.5 to 1.5 GB depending on the sector. A miner can leave these batches out
for a small connection.

## 21. The batch file of version 3

Little-endian, no padding.

| Bytes | Field |
|---|---|
| 4 | `NEBS` |
| 2 | version, 3 |
| 2 | zero |
| 4 | number of stars, at most 2048 |
| 2 | sector |
| 1 | camera, 1 to 4 |
| 1 | CCD, 1 to 4 |
| 4 | number of images |
| 32 | BLAKE3 of the image keys in order, each followed by a newline (0x0A) |
| 2 | first row of the strip |
| 2 | rows in the strip, 9 to 64 |
| then, for each star | |
| 1 | flags: 0, or 1 to search the light curve with its flux flipped |
| 1 | zero |
| 2 | column of the aperture center in the image, from 0 |
| 2 | row of the aperture center in the image, from 0 |

A star's row is at least the first row plus 4 and below the first row plus the rows minus 4, and its column is at
least 4. A reader rejects the whole file when the magic or the version is different, a count or a range breaks
these rules, or the file is not exactly as long as the table says.

The images are the keys of the bucket under `tess/public/ffi/s` and the sector in four digits, then a year folder,
then a day folder, then `<camera>-<ccd>/`, that end in `_ffic.fits`: the calibrated full-frame images. The miner
lists them (folders with the delimiter `/`, every page of each listing) and sorts them as byte strings. When their
count or their hash differs from the batch, it sends no result.

## 22. Reading an image

For each image in order, the miner reads the file from byte 0: 23,040 bytes first, then twice as many while the two
headers run past what was read, up to 8 times as many. A file shorter than what was asked gives what it has.

- The primary header holds `SIMPLE = T`, `NAXIS` 0 or no `NAXIS`, and the numbers `TSTART` and `TSTOP`.
- The second header holds `XTENSION = 'IMAGE'` and the whole numbers `BITPIX` (-32), `NAXIS1` (the width),
  `NAXIS2` (the height) and `DQUALITY`. The pixels start right after it.

When an image breaks this, or the strip does not fit it (the first row plus the rows above the height, or a column
plus 4 not below the width), the miner sends no result. An image whose `DQUALITY` is not 0 is skipped. Otherwise
the miner reads bytes `start + first * width * 4` to `start + (first + rows) * width * 4 - 1`: the rows of the
strip, big-endian 32-bit floats, each widened to 64 bits. The time of the image is `(TSTART + TSTOP) / 2`. A read
that still fails after a few tries means no result for the batch.

## 23. The flux of a star in an image

For the star at column `c` and row `r`:

1. The background is the median (section 16) of the pixels at a Chebyshev distance of 3 or 4 from `(c, r)` that
   hold a finite value. There are at most 56 of them, and with fewer than 28 the image gives no flux for this star.
2. The flux is the sum of `pixel - background` over the 9 pixels at a distance of at most 1, rows in increasing
   order and, in each row, columns in increasing order, starting from 0. When one of those pixels is not finite,
   the image gives no flux for this star.

The light curve of the star is the time and the flux of each image that gave one, in the order of the images.
Section 16 makes the slots from step 3 on, with no flag columns: step 3 keeps the rows with a finite time and a
finite flux above 0. The status is 0, 2 or 3.

## 24. Result, checks and transport of version 3

The result file is that of section 18 with the version 3, one record per star in the order of the batch. TIC, RA,
Dec and magnitude are zero: the server knows the stars. `GET /sky/v3/batch` answers 200 and a batch of version 3,
or 204, and `POST /sky/v3/result` takes the result. A miner asks for version 3 first, unless it leaves these batches
out, then for version 5 (section 29), then for version 2, then for version 1.

The server cuts a batch without reading a pixel. It lists the images of the CCD, reads the coordinates of the
middle image, takes the stars of TESS magnitude 13.5 to 16 from the TESS Input Catalog, and places each on the
nearest pixel (`science/sky-search/strips.py`). A strip is 15 rows: the stars of its 7 middle rows, and 4 rows
above and below for their background.

The server checks the form of a result, that a light curve that was not searched has no entry, and a few entries
one by one on the slots it returns. It cannot check the photometry without reading the strip, so now and then it
reads the strip of an agreed batch again and measures 8 of its stars. When one record differs, the batch goes back
in play and the miners that sent it are refused once. When two results of a strip differ, the batch goes back in
play too, since the server never measures a whole strip itself.

- `science/sky-search/images.py` is the Python reference of sections 20 to 24; `python images.py --check` runs its
  self-check without network.
- `node/crates/neb-sky` has the same in Rust (`images`). `neb-sky` and both miners take batches of version 3 unless
  `--sky-light` is given.
- `vectors/sky-search-images.txt` holds a strip over 2,100 small images that both references build from integers:
  three stars, two of them dimming every 389 and every 233 images, the first one again with its flux flipped, one
  image flagged and one pixel without a value. It gives the record of each star and the hash of the result file.

## 25. Version 4: objects that move

Versions 1 to 3 look for stars that dim. Version 4 is a second search on the same full-frame images, for objects
that move: a distant body of the solar system crosses a few pixels a day and is too faint for any single image.
The method is shift and stack. The server removes everything that does not move and hands out a stack of cleaned
images. The miner adds the images along straight paths, one for each pair of speeds and each pixel, and an object
adds up along its own path and nowhere else.

The floating point happens once, on the server (section 28). What the miner runs is sums and one integer division
per path, so every implementation returns the same bytes for the same batch.

A batch of version 4 costs processor time and no download beyond the batch file itself. A miner takes these batches
when it is started with `--sky-moving`.

## 26. The batch file of version 4

Integers are little endian. The file is at most 64 MiB.

| Offset | Size | Field |
|---|---|---|
| 0 | 4 | the ASCII characters `NEBS` |
| 4 | 2 | version, 4 |
| 6 | 2 | zero |
| 8 | 2 | N, the images: 1 to 2,048 |
| 10 | 2 | H, the rows of an image: 1 to 512 |
| 12 | 2 | W, the columns of an image: 1 to 512 |
| 14 | 2 | V, the speeds per axis: 1 to 255 |
| 16 | 2 | V0, the index of speed zero, below V |
| 18 | 2 | zero |
| 20 | 4 | VMIN2, unsigned |
| 24 | 4 | DMIN, unsigned |
| 28 | 4 | zero |
| 32 | 2 N V | SH, int16: the shift in pixels of image k for speed index i, at `k * V + i` |
| | 2 N H W | A, int16: the signal of image k at row y and column x, at `(k * H + y) * W + x` |
| | 2 N H W | WT, uint16: the weight of the same pixel, in the same order |

A file with another length, a size out of range or a reserved field that is not zero is refused. The same table
SH serves rows and columns: speed index i moves image k by `SH[k, i]` rows, speed index j by `SH[k, j]` columns.

## 27. The paths and the result file of version 4

A path is a pair of speed indexes, i for rows and j for columns, and a pixel (y, x) of the image. Along it:

```
n = sum over k of A[k, y + SH[k, i], x + SH[k, j]]
d = sum over k of WT[k, y + SH[k, i], x + SH[k, j]]
q = (n * n * 1024) div d, and 0 when d is 0
```

A term whose row or column falls outside the image counts for zero in both sums. With 2,048 images at most,
`n * n * 1024` stays below 2^63.

The score of the path is q when `n > 0`, `d >= DMIN` and `(i - V0)^2 + (j - V0)^2 >= VMIN2`. Otherwise it is 0. The
second rule leaves out paths that spend too long outside the image. The third leaves out the speeds near zero,
where what is left of a star would add up as well.

The signed value of the path is q when `n >= 0` and -q when `n < 0`.

For each pair (i, j) the result holds five signed 64-bit integers:

1. the best score over all pixels;
2. the pixel `y * W + x` of that score, the lowest one when several pixels have it (0 when the best score is 0);
3. the entry `c div 4` of the signed values of the c pixels with `d >= DMIN`, sorted upward and counted from 0;
4. the entry `c div 2` of the same values;
5. the entry `3c div 4` of the same values.

The last three are zero when c is 0.

The result file is the header of section 8 with the version 4 and the count `V * V`, then the five integers of each
pair in the order `i * V + j`: 44 + 40 V V bytes.

The three quartiles let the server say how far a best score stands above the other paths of its pair of speeds.
With r the signed square root, it ranks a pair by `(r(best) - r(q50)) / ((r(q75) - r(q25)) / 1.349)`.

## 28. Server side, checks and transport of version 4

The server makes a stack from a cutout of the full-frame images of one sector
(`science/sky-search/moving_batch.py`). It averages the images into bins of three hours, removes from the bins the
time patterns that all pixels share, takes from each pixel its median over the bins 1.5 to 3 days away, and measures
the noise of each pixel and each bin. Each bin then goes through the matched filter of a point source: filtering each bin and
adding along a path equals adding and then filtering, so the miner only adds. A is the filtered signal over variance
and WT the filtered weight, each scaled to fill its type. `SH[k, i]` is the speed of index i times the time of bin k
from the middle of the sector, rounded to a pixel. DMIN is half the median weight of a pixel summed over all bins.

A cutout wider than a batch is cut into tiles that overlap, since an object near an edge leaves its tile.
`science/sky-search/moving_feed.py` reads the images of a camera CCD from the archive itself, 256 rows at a time, and
cuts each band of rows into tiles of 256 pixels that overlap by 64. It takes the CCDs whose center is 36 degrees or
more from the ecliptic, the nearest to the plane of the Milky Way first.

`GET /sky/v4/batch` answers 200 and a batch of version 4, or 204, and `POST /sky/v4/result` takes the result, with
the query fields and the codes of section 10. A server without version 4 answers 404. A miner started with
`--sky-moving` asks for version 4 first, then for the other versions in the order of section 24.

Before a batch leaves, the server computes three pairs of speeds itself and keeps them: a result that differs on
one of them is refused. For a few other pairs it adds up the path of the pixel the result names and compares the
score. A batch is agreed when two miners return the same file. When two results differ, both are dropped and the
batch is handed out again. The server sends one batch of version 4 at a time and answers 204 to a miner that asks
meanwhile. Once a batch is agreed the server keeps its strongest paths and drops the file.

A strong path is a place to look, not a detection. What comes next is outside this document: the same object in
another sector, then in the archives of other surveys.

- `science/sky-search/moving_ref.py` is the Python reference of sections 26 and 27; `python moving_ref.py --check`
  runs its self-check.
- `node/crates/neb-sky` has the same in Rust (`moving`), on processor threads. `neb-sky` and both miners take
  batches of version 4 when `--sky-moving` is given.
- `vectors/sky-search-moving.txt` starts with the line `neb-sky-search-moving-vectors 1`. Each `batch` line holds a
  batch file in hexadecimal, the entries of its result, and the BLAKE3 hash of its result file. The three batches
  are noise with shifts that leave the image, an object on one path, and the largest values the format allows with
  one pixel of zero weight.

## 29. Version 5: short brightenings

Versions 1 to 3 look for stars that dim. Version 5 runs the same box search for the other sign, on the light curve
files of version 2: a star that brightens for a few tens of minutes at a fixed period. That is what a compact
companion does when its orbit is seen edge-on: a white dwarf, a neutron star or a black hole passes in front of the
star once per orbit and bends the light of the star toward the observer. For a companion of mass `M` on an orbit of
radius `a` and period `P` around a star of radius `R`, the star brightens by `8 G M a / (c^2 R^2)` for at most
`P R / (pi a)`. On a star like the Sun, a white dwarf on an orbit of three days gives one part in ten thousand. On a
red dwarf of 0.3 solar radius, ten solar masses on the same orbit give 3.6% for 22 minutes.

The slots of an hour hide a pulse that short, and the cleaning of section 16 removes what rises. So version 5 has
slots of ten minutes (section 30) and a grid of its own. The batch file is that of section 15 with the version 5.
The result file is that of section 18 with the version 5, and a record holds up to 4,320 slots.

The search is that of sections 5 and 6, with these constants in place of those of section 4. `GROUP`, `KEEP` and
`MIN_IN` do not change.

| Name | Value | Meaning |
|---|---|---|
| `UNIT` | 4096 | time units in one slot (ten minutes) |
| `BIN` | 2048 | time units in one phase bin (five minutes) |
| `WIDTHS` | 4, 6, 9, 12 | box widths in phase bins: 20, 30, 45 and 60 minutes |
| `P_MIN` | 294,912 | shortest trial period (half a day) |
| `P_MAX` | 5,013,504 | longest trial period (eight and a half days) |
| `MAX_SLOTS` | 4320 | longest light curve (thirty days) |

The trial periods follow the rule of section 4: `p[0] = P_MIN` and `p[k+1] = p[k] + floor(p[k] / 8192)`, as long as
`p[k] <= P_MAX`. There are 23,319 of them. The last one is 5,013,120.

A brightening is a negative slot (section 30), so the positive `d` of section 5 marks a box above the mean of the
light curve. With `n <= 4320`, `|d| <= 254 * r * (n - r)`, which stays below `2^31`, so `d * d` stays below `2^63`.

For a light curve of 27 days, about 3,700 slots, the search costs about `1.6 * 10^8` additions, three times the
search of section 12. The download is that of version 2: one file of about 150 KB per item.

## 30. From a file to slots of ten minutes

Steps 1 to 4 of section 16 apply as they are, with the same statuses (section 17). Then:

5. The trend: `w = 1 / median(t[i+1] - t[i])`, unusable when not finite or `9 * 10^15` or more, and
   `n = max(3, floor(0.25 / median(t[i+1] - t[i])) | 1)`: a quarter of a day. The padding, `trend` and `flat` are
   those of step 5 of section 16.
6. The cleaning keeps a row when `flat[i] > median(flat) - 4 * scatter(flat)` and the row is in no edge of a gap,
   with the gaps and edges of step 6 of section 16. Nothing that rises is removed.
7. The slot of a kept row is `floor((t[i] - t[0]) * 144 + 0.5)`, the ten minutes its time is nearest to. With no
   kept row, or a last slot of 4320 or more, the status is "unusable". `m[k]` is the median of `flat` over the kept
   rows of slot `k`.
8. `scale` is `scatter` of the `m[k]`, or `0.0001` when that is 0. Slot `k` is
   `-clamp(round(m[k] / scale * 16), -127, 127)`, rounding halves to even, for each slot with rows, and -128 for the
   slots between them. There are `last slot + 1` slots. The status is "searched".

The sign changes in step 8, and nowhere else. An item with the flag 1 has its slots flipped as in section 16: the
search then looks for what dims at this cadence, and the server counts those entries as what noise alone gives.

The middle of slot `k` is `t[0] + k / 144` days. The middle of the first box of an entry with period `p`, start `a`
and width `q` phase bins is `(a * BIN + q * BIN / 2 - UNIT / 2) / UNIT` slots after the middle of slot 0.

## 31. Server side, checks and transport of version 5

`GET /sky/v5/batch` answers 200 and a batch of version 5, or 204, and `POST /sky/v5/result` takes the result, with
the query fields and the codes of section 10. A server without version 5 answers 404 and the miner goes on to
version 2. The checks are those of section 19, with the grid of section 29: the records the server computed before
the batch left, no entry on a light curve that was not searched, and a few entries checked one by one on the slots
the result returns. When two results differ, the server reads every file of the batch itself.

The server picks the stars (`science/sky-search/pulse_feed.py`). The brightening grows as `1 / R^2`, so only small
stars can show it: among the light curves version 2 has searched in sectors 27 and later, imaged every 10 minutes,
it keeps the Gaia DR3 sources with a parallax of 5 times its error or more, an absolute magnitude `M_G` of 7.5 or
fainter, a color `BP - RP` of 1.5 or redder and `M_G <= 2.6 * (BP - RP) + 8.2`. These are the late K and M dwarfs.
Their radius and mass come from a table of the dwarf sequence, good to about 15%.

The strength of an entry is `sqrt(score / n) / 16`: the height of its box in scatters of the mean of the slots
inside. For each agreed batch the server writes down the top entry of each light curve at a strength of 7 or more,
and measures it again passage by passage on the slots the miners returned. A signal gets a closer look when its
strength is 8 or more, three passages or more stand out, at least half of those observed, and none carries half of
it, no dip of comparable strength repeats at the same period, and its height and duration are those of a lens of 0.8
to 100 solar masses around that star.

The closer look has three parts. A period that more than three other stars of the same camera CCD share is a mark of
the instrument. The passages are measured in the images of the sky, on the pixels of the star: a brightening that
is absent there comes from a neighbor, and the server names the known variable stars within 30 arcminutes at that
period. Then the server looks up the files of the star in the other sectors and scans each one at the period the
first sector allows, against the same scan started at 200 other phases.

A signal that comes back in another sector is a candidate. A signal seen in one sector is not: three flares of a red
dwarf that happen to be evenly spaced look the same in the light curve and in the images.

- `science/sky-search/pulse.py` is the Python reference of sections 29 and 30; `python pulse.py --check` runs its
  self-check without network, and `python pulse_feed.py --check` that of the server side.
- `node/crates/neb-sky` has the same in Rust (`archive::PULSES`, on the grid `PULSE_GRID`). `neb-sky` and both
  miners ask for version 5 whenever the sky search is on.
- `vectors/sky-search-pulse.txt` starts with the line `neb-sky-search-pulse-vectors 1`. It holds four light curve
  files that both references build from integers, with a pulse of 3% every 389 points: two searched, at cadences of
  10 and 30 minutes, one not faint and one with too few points. Then a broken file, a missing one and the first file
  again with its slots flipped. It gives the record of each item and the hash of the result file.
