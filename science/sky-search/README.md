# Sky search: reference, batch server and test miner

The sky search is a job that mining software can run next to mining: a box search for repeating dips in the light
curves of faint TESS stars. [`spec/sky-search.md`](../../spec/sky-search.md) defines it. This folder holds the
reference of the job and everything the server side does. Nothing here touches the consensus rules.

The stars are the ones [`science/tess-faint`](../tess-faint) searched by hand: fainter than T = 13.5, which the
main TESS searches leave out. Miners run the box search. In version 1 the server prepares the light curves; in
version 2 each miner downloads them from the public archive and prepares them itself, so the pace no longer depends
on the server's network. The server checks the results and runs the tests that say which star dims. Version 5 runs
the same search for the other sign, short brightenings that repeat, on the small stars of that list.

## Files

| file | what it does |
|---|---|
| `sky_ref.py` | the reference of the job, integers only |
| `prepare.py` | a light curve becomes one int8 per hour: the only step with floating point before the miners |
| `archive.py` | version 2: batches of archive keys, the light curve file read and prepared to the bit, the records of a result |
| `images.py` | version 3: strips of full-frame images, the rows of each image read by range, the flux of each star |
| `strips.py` | version 3, server side: the images of a CCD, the faint stars of each strip from the TESS Input Catalog |
| `batch_server.py` | reads the archive, cuts batches, hands them to miners, checks and compares the results |
| `sift.py` | detection tests on the slots of an agreed batch, then the pixel test on the strongest signals |
| `keep_on.py` | the loop of the services: waits when the archive is away or the database is busy |
| `check_services.py` | tests the services against an archive away, a busy database and a miner alone |
| `sky_client.py` | a miner as small as it gets; `--engine COMMAND` tries any implementation against a server |
| `make_vectors.py` | writes `vectors/sky-search.txt` |
| `moving_ref.py` | version 4: the reference of the search for moving objects in a stack of images, integers only |
| `moving_batch.py` | version 4, server side: a cutout of the full-frame images cleaned once, cut into tiles and turned into integers |
| `moving_feed.py` | version 4, server side: reads the images of a camera CCD from the archive, band after band, and keeps the queue of stacks filled |
| `pulse.py` | version 5: the reference of the search for short brightenings, a light curve file read into slots of ten minutes |
| `pulse_feed.py` | version 5, server side: picks the small stars, keeps the queue of lists filled, sorts the signals and looks for each one in the other sectors of its star |

The Rust side is the crate `node/crates/neb-sky`: the same job, and the client that `neb-miner-cpu` and
`neb-miner-gpu` start with `--sky`.

## Run it

The scripts need Python 3 with the packages of `science/kbonus/requirements.txt`.

A server is three processes on one SQLite file:

```
python batch_server.py serve sky.db --host 0.0.0.0 --port 8787
python batch_server.py watch sky.db --pace 1 --feed /path/to/site/science/sky.json
python batch_server.py sort sky.db --pixel-every 60
```

`watch` walks the sectors of the TESS-Gaia light curves in the public MAST bucket, the newest first, and looks for
new sectors every six hours. It cuts batches of version 2 first: lists of keys, for which it reads only the few files
it checks. While `--ahead` batches of version 2 wait for miners, it cuts batches of version 1 for the miners that
only know version 1. `--pace` is the most light curve files it reads per second, `--ahead` the most batches no miner has answered yet before it stops reading, `--waiting` the
most batches of stars that wait for their second miner, and `--page` the files it reads between two rounds of writing
the feed. `--feed` is the file the science page of the
site reads. It holds the counts of each step, the signals the pixel test decided, and when miners searched: the last
search, the miners of the last day and week, and the stars searched each day. It carries no miner address.

`sort` runs the detection tests on the agreed batches, then the pixel test on the strongest signals, one every
`--pixel-every` seconds. When the archive is away or the database is busy, `watch` and `sort` wait a minute and go on.
`python check_services.py` tests that without network.

A miner can be any of these:

```
neb-sky --sky http://SERVER:8787 --sky-threads 2
neb-miner-cpu --node HOST:PORT --dataset FILE --sky http://SERVER:8787 --sky-threads 2
python sky_client.py --url http://SERVER:8787
```

`neb-sky` runs next to any miner and does not mine. It uses a quarter of the processor threads unless `--sky-threads`
sets another number. When the server has no batch, it asks again every minute.

`neb-sky` reads what it needs from the archive itself. It asks for a batch of version 3 first (a strip of one CCD
over a whole sector, 0.5 to 1.5 GB to download), then version 5 and version 2 (light curve files of about 150 KB
each), then version 1. `--sky-light` leaves out version 3 for a small connection. `watch --ahead-images N` cuts strips of the newest sectors of full-frame images, the two newest left out because the archive is still filling them. Once an hour it retires a waiting strip whose images the archive no longer lists as the strip names them, and
`--audit-every H` makes the server read one agreed strip again every H hours (24 by default) and measure 8 of its
stars, to check the photometry of the miners. `python batch_server.py ingest sky.db --strip SECTOR CAMERA CCD FIRST_ROW --limit N` cuts
one strip for a test.
`sky_client.py` does the same with the Python reference. `python batch_server.py ingest sky.db --fields 2 --list`
cuts a few batches of version 2 for a test.

## What a server costs

| what | size | how often |
|---|---|---|
| a light curve file of the archive | 152,640 bytes | each star the server reads |
| a cutout of the full-frame images (pixel test) | 9.8 MB, four cutouts, all the same size | 19 of the 300 stars of the table below, so about 6 stars in 100 |
| one star in the database | about 2 KB: its slots, the results of two miners, its signal row | each star |
| preparing a light curve | a few milliseconds of one processor core | each star |

The images are most of the traffic: about 620 KB per star searched, against 153 KB for the star itself. Read
at one star per second, the light curves are about 400 GB a month and the images, if every signal were tested,
about 1.6 TB. Two settings bound this:

- `--pace` is the most light curve files read per second: 1 means about 400 GB a month.
- `--pixel-every` is the seconds between two pixel tests. Signals wait in a queue, strongest first, and the page
  counts them. 60 seconds means about 420 GB a month.

Memory and processor stay small at these rates.

In version 2 the server reads 3 files of each batch, the ones it checks, instead of all of them: about a twentieth
of the light curve traffic. The pixel test stays on the server.

## What was checked

- The Python reference and the Rust crate return the same bytes on the 11 light curves of
  `vectors/sky-search.txt`.
- On 80 light curves that `science/tess-faint` kept, the period that search found is among the 32 entries of the
  integer search 80 times (`python prepare.py --compare HUNT_CSV`).
- The seven signals of the second run of `science/tess-faint`, sent through the whole chain (slots, search, server,
  detection tests on the slots, pixel test): seven at the same period, and the pixel test puts six on their star
  and one on its neighbor, as before. One of the six was a blend there and is on target here.
- The detection tests on the slots against the same tests on the full light curves, 300 stars of that run
  (`python sift.py --compare HUNT_CSV`):

  | sent to the pixel test, away from one day | full light curves | slots | both | flipped, full | flipped, slots |
  |---|---|---|---|---|---|
  | MES of 10 or more | 15 | 40 | 14 | 8 | 39 |
  | MES of 12 or more | 12 | 23 | 11 | 6 | 19 |
  | MES of 15 or more | 11 | 19 | 9 | 3 | 13 |
  | MES of 18 or more | 6 | 12 | 5 | 0 | 8 |
  | MES of 22 or more | 3 | 7 | 3 | 0 | 3 |

  The integer search tries more boxes than the search of `science/tess-faint`, so more light curves pass a given
  cut, flipped ones included: about twice as many. The server sends a signal to the pixel test from a MES of 15.
  The seven signals above measure 18.5 to 38.3 on the slots.
- Version 2: the Python reference and the Rust crate return the same record, byte for byte, for 260 TESS-Gaia light
  curve files of faint stars (sectors 1 to 55, cadences of 10 and 30 minutes), and the same records as the
  preparation of version 1 on the 256 of them with enough points. `vectors/sky-search-archive.txt` holds files both
  build from integers. A test server cut three batches of version 2 from 86 keys of sector 40; `neb-sky` and
  `sky_client.py` each downloaded the files from the archive, returned the same three result files, and the server
  agreed all three with no refusal.
- Version 3: the two references return the same records on the strip of `vectors/sky-search-images.txt`. A test
  server cut one strip of sector 40, camera 2, CCD 4, rows 0 to 14, with 150 stars from the catalog and 10 of them
  flipped. `neb-sky` and `sky_client.py` each read the 3,927 images of that CCD from the
  archive, about 590 MB, and returned the same result file. The batch was agreed with no refusal. The eclipsing
  binary TIC 122061758, in that strip, came out detected at 2.7387 days with a MES of 43.3; the search of
  `science/tess-faint` found 2.7452 days on its TESS-Gaia light curve.
- Version 5: the two references return the same records on the files of `vectors/sky-search-pulse.txt`. A test
  server asked the Gaia archive about 32 stars of sector 53, kept all 32 as small dwarfs and cut two lists. `neb-sky`
  and `sky_client.py` each downloaded the files from the archive and returned the same two result files, and the
  server agreed both with no refusal. On a list of eight stars whose light curve shows a brightening that repeats,
  all eight came out with a strength of 8.4 to 25. Four fell at the tests on the slots. The closer look found the
  other four absent from the pixels of their star, and VSX names an eclipsing binary at a matching period near two
  of them: V0418 Dra and NU Dra.

## Limits

- Version 5 sees a pulse of a few percent on the brightest of the small stars and little else: the noise of a
  ten-minute point is about 1% at T = 14 and 3% or more beyond T = 15.5, and a pulse shorter than 20 minutes is one
  or two points. A neutron star or a white dwarf gives a pulse below that noise. A search of 17,288 small dwarfs of
  sectors 52 and 53 with the float version of these tests left no signal that came back in another sector.
- The radius and mass of a small dwarf come from a coarse table, good to about 15%, and so does the mass of a lens.
- The search runs on processor threads in both miners. There is no kernel for cards yet.
- In version 1 the server downloads every light curve it hands out: at 1 file per second, a sector of several
  million stars takes months. Version 2 lifts this for the miners that use it; the miners that only know version 1
  still go at the server's pace.
- Miners speak plain HTTP. The server checks every result, and it tells miners apart by the address they give or
  by their network address: one person can pose as two. The light curves whose entries the server computed itself
  are the check that counts.
- Version 3 measures each star in a 3 x 3 aperture with the median of the pixels around it as background. The
  light of neighbors falls in the aperture: on TIC 122061758 the eclipse is about 8% deep in the aperture against
  about 23% in its TESS-Gaia light curve. The pixel test says which star dims.
- The server cannot check the photometry of a strip without reading it, about 0.5 to 1.5 GB. It reads one agreed
  strip every `--audit-every` hours and measures 8 of its stars, with about 60 MB of memory; between two audits, two
  miners that send the same wrong file get agreed. A real audit of the strip of sector 40 took 3 minutes and
  agreed with the two miners.
- The depth of a signal is read from the slots, and a slot cannot go below about 8 times the scatter. On a deep
  eclipse the depth is a lower bound, and the feed marks it.
- The archive holds sectors 1 to 55. A new sector is read when its light curves appear there, which is later than
  the release of its images.
- A signal on its star is a candidate. Noise alone gives repeating dips too, and the flipped light curves of each
  batch count them.

## Short brightenings (version 5)

`pulse.py` and `pulse_feed.py` search the same light curve files for the other sign: a star that brightens for 10 to
40 minutes once per orbit, when a compact companion passes in front of it and bends its light toward us. The height
grows as the star gets smaller, so the search keeps to the late K and M dwarfs, a few percent of the faint stars.
Sections 29 to 31 of the specification define it.

```
python pulse_feed.py watch sky.db
python pulse_feed.py found sky.db
```

`watch` runs next to `batch_server.py watch`, on the same database. It takes the stars version 2 has searched in
sectors 27 and later, asks the Gaia archive of ESA for their color and parallax, 2,000 at a time or fewer, and cuts
lists of `--size` small dwarfs while fewer than `--ahead` lists wait for miners. Miners need no option for these
batches. When two miners agree on a list it writes down the signals of a strength of 7 or more, and every `--every`
seconds it takes the strongest signal that passed the tests on the slots for a closer look: the cutout of the
full-frame images of its sector (about 3 MB), the variable stars of VSX within 30 arcminutes, and the files of the same
star in the other sectors, found by asking the archive for each camera CCD of each sector. `found` lists the signals
with their verdict, and `--all` adds the ones that got no closer look.

| verdict | what it means |
|---|---|
| `returns` | the signal stands above 200 other phases in another sector of the star: a candidate |
| `does not return` | the other sectors of the star were scanned and show nothing |
| `one sector` | the archive has no other searchable sector of the star |
| `look-alike` | the brightening is absent from the pixels of the star: it comes from a neighbor |
| `shared period` | more than three other stars of the same camera CCD have this period |

`python pulse.py --check` and `python pulse_feed.py --check` are the self-checks, and need no network.

## Moving objects (version 4)

`moving_ref.py` and `moving_batch.py` are a second search on the same full-frame images, for objects that move: a
distant body of the solar system crosses a few pixels a day and is too faint for any single image. The method is
shift and stack. The server removes everything that does not move, then the images are added along straight paths,
one for each speed and each pixel, and an object adds up along its own path.

The split is the one of the transit search: the floating point happens once on the server (`moving_batch.py`), and
the part a miner runs is sums and one integer division (`moving_ref.py`, and `moving` in the crate `neb-sky`), so
two implementations are compared byte for byte. Sections 25 to 28 of the specification define it.

```
python moving_batch.py --ingest sky.db CUBE.npz --name "sector 5, camera 1, CCD 3"
neb-sky --sky http://SERVER:8787 --sky-moving
python moving_batch.py --found sky.db
```

`CUBE.npz` holds `cube`, the flux of a cutout of the full-frame images of one sector, and `time` in days. `--ingest`
cleans it, cuts it into tiles of 256 pixels that overlap by 64 and puts one batch per tile in the database of the
server. Miners take these batches when they are started with `--sky-moving`. `--found` lists the strongest paths of
the batches two miners agreed on, in pixels of the cutout.

```
python moving_feed.py watch sky.db DIR --every 6
python moving_feed.py plan sky.db
```

`watch` needs no file: it reads the full-frame images from the archive, 256 rows of a camera CCD at a time (2 to 3 GB
for a sector of the first 26), averages them into bins of three hours in `DIR`, and cuts a tile into a stack each time
fewer than `--ahead` stacks wait for miners. `--every` is the hours between two bands, which sets what the server
downloads in a day. It takes the CCDs whose center is 36 degrees or more from the ecliptic, where the searches made
so far in these images did not look, and starts with the ones nearest the plane of the Milky Way; `plan` prints
them in that order. It runs next to `batch_server.py watch`, on the same database. When two miners agree on a stack
its strongest paths are kept and the stack is dropped.

```
python moving_batch.py CUBE.npz BATCH --inject 120,30,-2.0,1.2,2
python moving_ref.py BATCH RESULT
python moving_batch.py --rank BATCH RESULT
```

These three run one batch by hand. `--inject` adds a simulated object before the cleaning. The test of the search
is that simulated objects come back at the right position and speed. `python moving_ref.py --check` and
`python moving_batch.py --check` are the self-checks, and need no data.

The server does not build the cutout: the script that reads the images of a sector into `CUBE.npz` is not in this
folder. A strong path is a place to look, not a detection.
